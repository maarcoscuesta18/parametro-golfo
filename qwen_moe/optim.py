"""NorMuon V5 vectorizado para tronco y expertos MoE, con AdamW auxiliar."""

import math
from functools import cache

import torch
import torch.distributed as dist


def _cautious_update(p, delta, wd_lr, gain):
    decay = torch.where(p * delta > 0, p * wd_lr, 0.0)
    p.sub_(delta * gain + decay)


@cache
def _compiled_cautious_update():
    return torch.compile(_cautious_update, dynamic=True)


def _touch_lexical_wd(param, grad, multiplier):
    touched = grad.ne(0).any(dim=-1, keepdim=True)
    param.mul_(torch.where(touched, multiplier, 1.0))


@cache
def _compiled_touch_lexical_wd():
    return torch.compile(_touch_lexical_wd, dynamic=True)


def wsd(i, steps, warmup=0.02, cooldown=0.20, floor=0.03, curve="1-sqrt"):
    """Paso de base cero. Subida lineal, meseta y caída hasta el mismo mínimo."""
    if not 0 <= i < steps or not 0 < warmup < 1 or not 0 < cooldown <= 1 - warmup:
        raise ValueError("Paso o fracciones WSD fuera del plan")
    progress = (i + 1) / steps
    if curve not in ("1-sqrt", "linear"):
        raise ValueError("Curva WSD desconocida")
    decay = max(0.0, (progress - (1 - cooldown)) / cooldown)
    if curve == "1-sqrt":
        decay = math.sqrt(decay)
    return min(1.0, progress / warmup, 1.0 - (1 - floor) * decay)


def router_rate(step, steps, gamma, taper, cooldown):
    """Sesgo tras el paso (base uno). Con rampa llega a cero en el último paso."""
    if not taper:
        return gamma if step <= steps * 9 // 10 else 0.0
    return gamma * min(1.0, (steps - step) / (steps * cooldown))


POLAR_EXPRESS = {
    2: (
        (6.68573, -17.812516, 12.620552),
        (2.549401, -1.890105, 0.44558),
    ),
    3: (
        (7.634642, -21.463464, 15.460173),
        (3.19291, -2.350837, 0.479372),
        (2.234477, -1.615304, 0.416628),
    ),
    4: (
        (8.013242, -22.925795, 16.599446),
        (3.60712, -2.648745, 0.511957),
        (2.6536, -1.939187, 0.435022),
        (1.969136, -1.357342, 0.390671),
    ),
    5: (
        (8.013242, -22.925795, 16.599446),
        (3.60712, -2.648745, 0.511957),
        (2.6536, -1.939187, 0.435022),
        (1.949639, -1.317422, 0.37171),
        (1.877944, -1.255671, 0.377726),
    ),
}


def orthogonalize(update, steps, refine=False, *, reuse=False, polar=False):
    """Newton–Schulz quíntico en lote (o Polar Express por paso). Calcula el Gram de menor tamaño."""
    tall = update.size(-2) > update.size(-1)
    x = update.mT if tall else update
    use_polar = polar and steps in POLAR_EXPRESS
    denom = x.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)
    x = x / (denom * 1.01 if use_polar else denom)
    if x.is_cuda and torch.cuda.is_bf16_supported(including_emulation=False):
        x = x.bfloat16()
    if reuse:
        # Dos espacios para X y dos para el Gram. No sobrescribir operandos de GEMM.
        scratch = torch.empty_like(x)
        gram = x.new_empty(len(x), x.size(-2), x.size(-2))
        poly = torch.empty_like(gram)
    schedule = POLAR_EXPRESS[steps] if use_polar else None
    for i in range(steps):
        if schedule is not None:
            a, b, c = schedule[i]
        elif refine and i == steps - 1:
            a, b, c = 1.875, -1.25, 0.375
        else:
            a, b, c = 3.4445, -4.775, 2.0315
        if reuse:
            torch.bmm(x, x.mT, out=gram)
            torch.baddbmm(gram, gram, gram, beta=b, alpha=c, out=poly)
            torch.baddbmm(x, poly, x, beta=a, out=scratch)
            x, scratch = scratch, x
        else:
            gram = x @ x.mT
            poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
            x = torch.baddbmm(x, poly, x, beta=a)
    return (x.mT if tall else x).to(update.dtype)


def _ns_flops(m, n, steps):
    a, b = min(m, n), max(m, n)
    return 2 * steps * (a**2) * (2 * b + a)


def distributed_ns(x, steps, refine, world, *, reuse=False, polar=False):
    """Reparte matrices completas. El relleno solo se usa para la comunicación."""
    if world == 1:
        return orthogonalize(x, steps, refine, reuse=reuse, polar=polar)
    size = (len(x) + world - 1) // world
    start = dist.get_rank() * size
    part = x[start : start + size]
    send = x.new_zeros(size, *x.shape[1:])
    if len(part):
        send[: len(part)] = orthogonalize(part, steps, refine, reuse=reuse, polar=polar)
    result = x.new_empty(world * size, *x.shape[1:])
    dist.all_gather_into_tensor(result, send)
    return result[: len(x)]


def _normuon_scale(
    update,
    grad,
    var,
    *,
    beta2,
    strength,
    grad_stats,
    columns,
    active,
    limit,
    factor=None,
):
    """NorMuon V5: normaliza a lo largo del eje corto con suelo relativo 1e-4 y restaura la norma de Frobenius."""
    if columns:
        update, grad, var = update.mT, grad.mT, var.mT
    source = grad if grad_stats else update
    rate = 1.0 - beta2
    var.lerp_(
        source.square().mean(dim=-1, keepdim=True),
        rate if active is None else active * rate,
    )
    target = torch.linalg.vector_norm(update, dim=(-2, -1), keepdim=True)
    if factor is not None:
        target.mul_(factor)
    if limit is not None:
        target = torch.where(limit > 0, target.minimum(limit), target)
    if strength > 0:
        floor = var.mean(dim=-2, keepdim=True) * 1e-4
        denom = var.maximum(floor).clamp_min_(1e-30).pow_(0.5 * strength)
        update.div_(denom)
    update.mul_(target / torch.linalg.vector_norm(update, dim=(-2, -1), keepdim=True).clamp_min(1e-30))


class AdEMAMix(torch.optim.Optimizer):
    """Pagliardini et al. (2024), algoritmo 1. Solo parámetros densos sin NorMuon."""

    def __init__(self, groups, beta2):
        super().__init__(groups, {"betas": (0.9, beta2, 0.995), "alpha": 3.0, "ramp": 1500})

    @torch.no_grad()
    def step(self, i, scale, steps=None):
        for group in self.param_groups:
            beta1, beta2, end = group["betas"]
            ramp = group["ramp"] if steps is None else min(group["ramp"], max(1, int(0.12 * steps)))
            f = min(1.0, i / ramp)
            # Interpolar la semivida de la media lenta de los gradientes.
            beta3 = math.exp(1 / ((1 - f) / math.log(beta1) + f / math.log(end)))
            lr = group["peak"] * scale
            ps = group["params"]
            for p in ps:
                if not self.state[p]:
                    self.state[p] = {key: torch.zeros_like(p) for key in ("fast", "slow", "var")}
            fast, slow, var = ([self.state[p][key] for p in ps] for key in ("fast", "slow", "var"))
            grads = [p.grad for p in ps]
            torch._foreach_lerp_(fast, grads, 1 - beta1)
            torch._foreach_lerp_(slow, grads, 1 - beta3)
            torch._foreach_mul_(var, beta2)
            torch._foreach_addcmul_(var, grads, grads, value=1 - beta2)
            direction = torch._foreach_div(fast, 1 - beta1 ** (i + 1))
            torch._foreach_add_(direction, slow, alpha=group["alpha"] * f)
            denom = torch._foreach_sqrt(var)
            torch._foreach_div_(denom, math.sqrt(1 - beta2 ** (i + 1)))
            torch._foreach_add_(denom, 1e-8)
            if group["weight_decay"]:
                torch._foreach_mul_(ps, 1 - lr * group["weight_decay"])
            torch._foreach_addcdiv_(ps, direction, denom, value=-lr)


class NorMuonV5MoE:
    """Aplica NorMuon V5 a las proyecciones de atención y a los MLP de cada bloque."""

    def __init__(
        self,
        model,
        batch=40,
        *,
        lr_muon=0.010,
        lr_experts=None,
        lr_router=0.001,
        lr_ple=0.007,
        lr_lexical=0.007,
        wd_lexical=None,
        lr_decay="1-sqrt",
        warmup=0.02,
        cooldown=0.20,
        taper=False,
        wd_muon=0.02,
        ns_trunk=5,
        ns_experts=3,
        strength=0.25,
        beta2=None,
        adapt=0.05,
        grad_stats=True,
        refine=False,
        qk_group=None,
        seed=101,
        max_ratio=0.0,
        world=1,
        adam_only=False,
        muon_ple=False,
    ):
        if any(type(x) is not int or x < 1 for x in (batch, ns_trunk, ns_experts, world)) or batch % world:
            raise ValueError("Lote, número de procesos o iteraciones Newton–Schulz inválidos")
        if not all(0 <= x <= 1 for x in (strength, adapt, max_ratio)):
            raise ValueError("strength, adapt y max_ratio deben estar en [0, 1]")
        if beta2 is not None and not 0 <= beta2 < 1:
            raise ValueError("beta2 debe estar en [0, 1)")
        if not 0 < lr_muon < math.inf or not 0 <= wd_muon < math.inf:
            raise ValueError("LR o decaimiento inválido")
        self.lr_experts = lr_muon if lr_experts is None else lr_experts
        if not all(0 < lr < math.inf for lr in (self.lr_experts, lr_router, lr_ple, lr_lexical)):
            raise ValueError("LR de expertos, router o memoria inválido")
        self.lr_router = lr_router
        wsd(0, 1, warmup, cooldown, curve=lr_decay)
        self.lr_decay = lr_decay
        self.lr_ple, self.lr_lexical = lr_ple, lr_lexical
        self.warmup, self.cooldown, self.taper = warmup, cooldown, taper
        self.adam_only = adam_only
        self.world = world
        self.max_ratio = max_ratio
        c = model.config
        self.v6 = c.v41
        self.v7 = c.v5
        self.v51 = c.v51
        self.polar = c.v51
        self.wd_lexical = (0.02 if c.v51 else 0.03 if self.v7 else 0.0) if wd_lexical is None else wd_lexical
        if not 0 <= self.wd_lexical < math.inf or self.wd_lexical * lr_lexical >= 1:
            raise ValueError("Decaimiento léxico inválido")
        self.floor = 0.005 if self.v7 else 0.03
        if self.v7 and (adam_only or muon_ple or max_ratio):
            raise ValueError("V5 requiere NorMuon V7 sin límite, AdEMAMix y tablas AdamW")
        self.load_ema = model.expert_load_ema if self.v6 else None
        self.expert_cap = (max_ratio or 0.04) if self.v6 else max_ratio
        self.schedules = {"base": (warmup, cooldown)}
        if self.v6:
            self.schedules.update(router=(0.02, 0.40), embeddings=(0.01, 0.30), head=(0.015, 0.35))
        if muon_ple and (adam_only or not c.v31):
            raise ValueError("NorMuon PLE requiere V3.1 y NorMuon")
        self.muon_ple = muon_ple
        self.heads = c.num_attention_heads
        self.qk_group = math.gcd(self.heads, max(1, self.heads // 2)) if qk_group is None else qk_group
        if self.qk_group <= 0 or self.heads % self.qk_group:
            raise ValueError("--grupo-qk debe dividir num_attention_heads")
        self.lr_muon = float(lr_muon)
        self.wd_muon = float(wd_muon)
        self.ns_trunk = int(ns_trunk)
        self.ns_experts = int(ns_experts)
        self.strength = float(strength)
        self.beta2 = (0.95 ** (batch / 64)) if beta2 is None else float(beta2)
        self.adapt = float(adapt)
        self.grad_stats = bool(grad_stats)
        self.refine = bool(refine)
        self.seed = int(seed)
        self.muon_step = 0
        self._lexical_param = None

        self.groups, adam, dense = {}, {}, {}
        for name, p in model.named_parameters():
            shared = name.endswith(("moe.shared_gu", "moe.shared_up", "moe.shared_down"))
            expert = name.endswith(("moe.w_up", "moe.w_gate", "moe.w_gate_up", "moe.w_down")) or (
                shared and not self.v51
            )
            router = name.endswith("moe.router.weight")
            trunk = (
                name.startswith("layers.")
                and p.ndim == 2
                and not router
                and ".ple_" not in name
                and not name.endswith(("head_gate.weight", "shared_gate.weight", "ve_gate.weight"))
            )
            if self.v7 and (
                name.endswith(
                    (
                        "ple_gate.weight",
                        "ple_proj.weight",
                        "lexproj.weight",
                        "mid_gate.weight",
                        "lexmid.weight",
                    )
                )
                or (
                    self.v51
                    and p.ndim == 2
                    and name.startswith(("lex_gates.", "lex_projs.", "rosa_gates.", "rosa_projs."))
                )
            ):
                trunk = True
            if self.v7 and name == "pointer.weight":
                self.groups[("pointer", (p.size(0) // 3, p.size(1)), 3)] = [p]
            elif name == "ple.weight" and muon_ple:
                self.groups[("ple", (c.vocab_size, c.ple_dim), c.num_hidden_layers)] = [p]
            elif shared and self.v51 and not adam_only:
                # El experto compartido procesa el 100 % de los tokens: usa LR y NS del tronco.
                e, m, n = p.shape
                self.groups.setdefault(("shared", (m, n), e), []).append(p)
            elif expert and not adam_only:
                e, m, n = p.shape
                self.groups.setdefault(("expert", (m, n), e), []).append(p)
            elif trunk and not adam_only:
                kind = "q_proj" if name.endswith(".q_proj.weight") else "trunk"
                self.groups.setdefault((kind, tuple(p.shape), 1), []).append(p)
            else:
                if name == "tokens.weight":
                    rates = (0.007, 0.1)
                elif name == "ple.weight":
                    rates = (lr_ple, 0.03 if self.v7 else 0.0)
                elif name == "lexical.weight":
                    # En V5.1 el decaimiento léxico se aplica solo a las filas tocadas en el lote.
                    self._lexical_param = p
                    rates = (lr_lexical, 0.0 if self.v51 else self.wd_lexical)
                elif name in ("value_embeds.weight", "rosa_embed.weight", "rosa_len.weight", "rosa_dist.weight"):
                    rates = (lr_ple, 0.0)
                elif router:
                    rates = (lr_router, 0.01)
                elif self.v7:
                    if name == "head.weight":
                        rates = (0.0025 if self.v51 else 0.0035, 0.02)
                    elif (
                        name in ("depth_gate", "x0_lambdas")
                        or (self.v51 and name.endswith("canon_taps"))
                        or (name.endswith(".weight") and p.ndim == 2)
                    ):
                        rates = (0.002, 0.0)
                    else:
                        rates = (0.008, 0.0)
                    dense.setdefault(rates, []).append(p)
                    continue
                elif c.v31 and (name.endswith("gate.weight") or name.startswith("confidence.")):
                    rates = (0.0014, 0.0)
                elif p.ndim >= 2:
                    rates = (0.0014, 0.1)
                else:
                    rates = (0.008, 0.0)
                schedule = "base"
                if self.v6:
                    if router:
                        schedule = "router"
                    elif name in ("tokens.weight", "ple.weight", "lexical.weight"):
                        schedule = "embeddings"
                    elif name == "head.weight":
                        schedule = "head"
                adam.setdefault((*rates, schedule), []).append(p)

        self.mix = (
            AdEMAMix(
                [{"params": g, "peak": lr, "weight_decay": wd} for (lr, wd), g in dense.items()],
                0.96 ** (batch / 100),
            )
            if self.v7
            else None
        )
        self.adam = torch.optim.AdamW(
            [{"params": g, "peak": lr, "weight_decay": wd, "schedule": key} for (lr, wd, key), g in adam.items()],
            betas=(0.9, 0.96 ** (batch / 100)),
            fused=next(model.parameters()).is_cuda,
        )

        self.buffers, self.variances = [], []
        for (kind, (m, n), e), ps in self.groups.items():
            total_b = len(ps) * e
            self.buffers.append(ps[0].new_zeros((total_b, m, n)))
            columns = (kind != "q_proj") and (m > n)
            vshape = (total_b, 1, n) if columns else (total_b, m, 1)
            self.variances.append(ps[0].new_zeros(vshape))

    def costs(self):
        ns = scalar = 0
        for (kind, (m, n), e), ps in self.groups.items():
            count = len(ps) * e
            steps = self.ns_experts if kind == "expert" else self.ns_trunk
            if kind == "q_proj":
                n_groups = self.heads // self.qk_group
                group_rows = self.qk_group * (m // self.heads)
                ns += count * n_groups * _ns_flops(group_rows, n, steps)
            else:
                ns += count * _ns_flops(m, n, steps)
            # NS se reparte. Cada réplica calcula momento, máscaras, varianza, normas y paso.
            scalar += (8 + 6 * steps + 64 * self.world) * count * m * n
            if self.v7:
                scalar += 5 * count * m * n * self.world
            if self.v6 and kind == "expert":
                scalar += (4 * m * n + 32) * count * self.world
        return ns, scalar

    def flops(self):
        return sum(self.costs())

    def state_dict(self):
        return {
            "adam": self.adam.state_dict(),
            **({"mix": self.mix.state_dict()} if self.v7 else {}),
            "buffers": self.buffers,
            "variances": self.variances,
            "muon_step": self.muon_step,
        }

    def load_state_dict(self, state):
        self.adam.load_state_dict(state["adam"])
        if self.v7:
            self.mix.load_state_dict(state["mix"])
        for dst, src in zip(self.buffers, state["buffers"], strict=True):
            dst.copy_(src)
        for dst, src in zip(self.variances, state["variances"], strict=True):
            dst.copy_(src)
        self.muon_step = int(state["muon_step"])

    def lr_scale(self, i, steps, schedule="base"):
        return wsd(i, steps, *self.schedules[schedule], self.floor, self.lr_decay)

    @torch.no_grad()
    def step(self, i, steps):
        scales = {key: self.lr_scale(i, steps, key) for key in self.schedules}
        scale = scales["base"]
        if self.v51 and self.wd_lexical > 0 and self._lexical_param is not None and self._lexical_param.grad is not None:
            # Decaimiento solo en filas con gradiente no nulo: evita memorizar repeticiones sin borrar n-gramas raros.
            fn = _compiled_touch_lexical_wd() if self._lexical_param.is_cuda else _touch_lexical_wd
            multiplier = 1.0 - self.lr_lexical * scale * self.wd_lexical
            if self._lexical_param.is_cuda:
                multiplier = self._lexical_param.new_full((), multiplier)
            fn(self._lexical_param, self._lexical_param.grad, multiplier)
        for group in self.adam.param_groups:
            group["lr"] = group["peak"] * scales[group.get("schedule", "base")]
        self.adam.step()
        if self.v7:
            self.mix.step(i, scale, steps if self.v51 else None)

        if self.adam_only:
            return 0.0014 * scale

        beta = min(0.95, 0.85 + i / 1000)
        trunk_lr = self.lr_muon * scale
        rng = torch.Generator().manual_seed((self.seed + self.muon_step) % 2**64)
        self.muon_step += 1

        for buf, var, ((kind, (m, n), e), ps) in zip(self.buffers, self.variances, self.groups.items(), strict=True):
            count = len(ps)
            if kind == "ple":
                grad = ps[0].grad.view(m, e, n).transpose(0, 1)
            elif kind == "pointer":
                grad = ps[0].grad.view(e, m, n)
            elif kind in ("expert", "shared"):
                grad = torch.cat([p.grad for p in ps], dim=0)
            else:
                grad = torch.stack([p.grad for p in ps], dim=0)

            # 1. Momento Nesterov adaptativo de V5
            if self.adapt > 0:
                dot = (grad * buf).sum(dim=(-2, -1), keepdim=True)
                g_norm = torch.linalg.vector_norm(grad, dim=(-2, -1), keepdim=True)
                b_norm = torch.linalg.vector_norm(buf, dim=(-2, -1), keepdim=True)
                cos = dot / (g_norm * b_norm).clamp_min(1e-30)
                eff = (beta + self.adapt * cos.clamp(-1.0, 0.0)).clamp_min(0.0)
            else:
                eff = beta
            buf.lerp_(grad, 1.0 - eff)
            direction = grad.lerp(buf, eff)
            if kind == "ple":
                unseen = ~grad.ne(0).any(dim=-1, keepdim=True)
                direction.masked_fill_(unseen, 0)

            # 2. Ortogonalización en lote (Q agrupado por cabezas aleatorias, Polar Express en V5.1)
            ns = self.ns_experts if kind == "expert" else self.ns_trunk
            if kind == "q_proj":
                hd = m // self.heads
                n_groups = self.heads // self.qk_group
                orders = torch.stack([torch.randperm(self.heads, generator=rng) for _ in range(count)])
                orders = orders.to(grad.device, non_blocking=True)
                q = direction.view(count, self.heads, hd, n)
                idx = orders[:, :, None, None].expand(count, self.heads, hd, n)
                groups = q.gather(1, idx).reshape(count * n_groups, self.qk_group * hd, n)
                orth = distributed_ns(
                    groups, ns, self.refine, self.world, reuse=self.v6 or self.v7, polar=self.polar
                ).view(count, self.heads, hd, n)
                update = torch.empty_like(q).scatter_(1, idx, orth).view(count, m, n)
            else:
                update = distributed_ns(
                    direction, ns, self.refine, self.world, reuse=self.v6 or self.v7, polar=self.polar
                )

            # 3. Normalización NorMuon V5 (strength=0.25, suelo relativo 1e-4, conserva norma)
            columns = (kind != "q_proj") and (m > n)
            lr = self.lr_experts * scale if kind == "expert" else trunk_lr
            if kind == "ple":
                lr = self.lr_ple * scale
            gain = lr * max(1.0, (m / n) ** 0.5)
            limit = None
            factor = None
            if self.v6 and kind == "expert":
                # El último experto es compartido. Gate y up están intercalados por experto.
                relative = self.load_ema.clamp_min(1e-6).pow(0.125).clamp_(0.85, 1.10)
                relative = torch.cat((relative, torch.ones_like(relative[:, :1])), dim=1)
                factor = relative.repeat_interleave(e // relative.size(1), dim=1).reshape(count * e, 1, 1)
                norms = torch.cat([p.norm(dim=(-2, -1), keepdim=True) for p in ps])
                limit = norms * (self.expert_cap / gain)
            elif self.max_ratio:
                if kind == "ple":
                    weights = ps[0].view(m, e, n).transpose(0, 1)
                else:
                    weights = torch.cat(ps) if kind == "expert" else torch.stack(ps)
                limit = weights.norm(dim=(-2, -1), keepdim=True) * (self.max_ratio / gain)
            # Un experto sin gradiente solo decae su momento. Congela pesos y varianza.
            active = None
            if kind == "expert":
                active = g_norm.ne(0) if self.adapt else grad.ne(0).any(dim=(-2, -1), keepdim=True)
            _normuon_scale(
                update,
                grad,
                var,
                beta2=self.beta2,
                strength=self.strength,
                grad_stats=self.grad_stats,
                columns=columns,
                active=active,
                limit=limit,
                factor=factor,
            )

            # 4. En V7 aplicar decaimiento solo si coincide con la dirección de descenso.
            if self.v7:
                if active is not None:
                    update.masked_fill_(~active, 0)
                wd_lr = self.wd_muon * lr
                upd_fn = _compiled_cautious_update() if ps[0].is_cuda else _cautious_update
                # Escalares en dispositivo y vistas planas como en GolfoUltra v8 (#334).
                # Evitar especializar por tasa y por forma en cada paso o grupo.
                if ps[0].is_cuda:
                    wd_lr = ps[0].new_full((), wd_lr)
                    gain = ps[0].new_full((), gain)
                for p, delta in zip(ps, update.split(e), strict=True):
                    if p.is_contiguous() and delta.is_contiguous():
                        upd_fn(p.view(-1), delta.view(-1), wd_lr, gain)
                    else:
                        upd_fn(p, delta.view_as(p), wd_lr, gain)
            elif kind == "ple":
                update.masked_fill_(unseen, 0)
                ps[0].view(m, e, n).add_(update.transpose(0, 1), alpha=-gain)
            elif kind == "expert":
                update.masked_fill_(~active, 0)
                decay = 1.0 - active.view(count, e, 1, 1) * (self.wd_muon * lr)
                torch._foreach_mul_(ps, decay.unbind(0))
                torch._foreach_add_(ps, update.view(count, e, m, n).unbind(0), alpha=-gain)
            else:
                torch._foreach_mul_(ps, 1.0 - self.wd_muon * lr)
                torch._foreach_add_(ps, update.unbind(0), alpha=-gain)
        return trunk_lr

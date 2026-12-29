"""100% NorMuon V5 vectorizado para tronco + todos los expertos MoE, con AdamW auxiliar."""
import torch


def orthogonalize(update, steps, refine=False):
    """Newton–Schulz quíntico en lote. Calcula el Gram de menor tamaño."""
    tall = update.size(-2) > update.size(-1)
    x = update.mT if tall else update
    x = x / x.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)
    if x.is_cuda and torch.cuda.is_bf16_supported(including_emulation=False):
        x = x.bfloat16()
    for i in range(steps):
        if refine and i == steps - 1:
            a, b, c = 1.875, -1.25, 0.375
        else:
            a, b, c = 3.4445, -4.775, 2.0315
        gram = x @ x.mT
        poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, poly, x, beta=a)
    return (x.mT if tall else x).to(update.dtype)


def _ns_flops(m, n, steps):
    a, b = min(m, n), max(m, n)
    return 2 * steps * (a**2) * (2 * b + a)


def _normuon_scale(update, grad, var, *, beta2, strength, grad_stats, columns):
    """NorMuon V5: normaliza a lo largo del eje corto con suelo relativo 1e-4 y restaura la norma de Frobenius."""
    if columns:
        update, grad, var = update.mT, grad.mT, var.mT
    source = grad if grad_stats else update
    var.lerp_(source.square().mean(dim=-1, keepdim=True), 1.0 - beta2)
    target = torch.linalg.vector_norm(update, dim=(-2, -1), keepdim=True)
    if strength > 0:
        floor = var.mean(dim=-2, keepdim=True) * 1e-4
        denom = var.maximum(floor).clamp_min_(1e-30).pow_(0.5 * strength)
        update.div_(denom)
    update.mul_(target / torch.linalg.vector_norm(update, dim=(-2, -1), keepdim=True).clamp_min(1e-30))


class NorMuonV5MoE:
    """Aplica NorMuon V5 al 100% de las matrices 2D del tronco y a todos los expertos MoE."""

    def __init__(self, model, batch=25, *, lr_muon=0.010, wd_muon=0.02, ns_trunk=5, ns_experts=3,
                 strength=0.25, beta2=None, adapt=0.05, grad_stats=True, refine=False,
                 qk_group=None, seed=101):
        c = model.config
        self.heads = c.num_attention_heads
        self.qk_group = self.heads // 2 if qk_group is None else int(qk_group)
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

        self.groups, adam = {}, {}
        for name, p in model.named_parameters():
            if name.startswith("layers.") and name.endswith(("moe.w_up", "moe.w_down")):
                # Tensores 3D de expertos (E, m, n): se apilan en (L*E, m, n) para una sola llamada baddbmm.
                e, m, n = p.shape
                key = ("expert", (m, n), e)
                self.groups.setdefault(key, []).append(p)
            elif name.startswith("layers.") and p.ndim == 2 and not name.endswith("moe.router.weight"):
                kind = "q_proj" if name.endswith(".q_proj.weight") else "trunk"
                key = (kind, tuple(p.shape), 1)
                self.groups.setdefault(key, []).append(p)
            else:
                if name == "tokens.weight":
                    rates = (.007, .1)
                elif name == "pairs.weight":
                    rates = (.006, .08)
                elif name.endswith("moe.router.weight"):
                    rates = (.003, .0)
                elif p.ndim == 2:
                    rates = (.0014, .1)
                else:
                    rates = (.008, .0)
                adam.setdefault(rates, []).append(p)

        self.adam = torch.optim.AdamW(
            [dict(params=g, peak=lr, weight_decay=wd) for (lr, wd), g in adam.items()],
            betas=(.9, .96 ** (batch / 100)),
            fused=next(model.parameters()).is_cuda,
        )

        self.buffers, self.variances = [], []
        for (kind, (m, n), e), ps in self.groups.items():
            total_b = len(ps) * e
            self.buffers.append(ps[0].new_zeros((total_b, m, n)))
            columns = (kind != "q_proj") and (m > n)
            vshape = (total_b, 1, n) if columns else (total_b, m, 1)
            self.variances.append(ps[0].new_zeros(vshape))

    def flops(self):
        total = 0
        for (kind, (m, n), e), ps in self.groups.items():
            count = len(ps) * e
            steps = self.ns_experts if kind == "expert" else self.ns_trunk
            if kind == "q_proj":
                n_groups = self.heads // self.qk_group
                group_rows = self.qk_group * (n // self.heads)
                total += count * n_groups * _ns_flops(group_rows, n, steps)
            else:
                total += count * _ns_flops(m, n, steps)
            # Coseno adaptativo, varianza de 1 eje, escalado NorMuon V5 y restauración de norma.
            total += 15 * count * m * n
        return total

    def state_dict(self):
        return {
            "adam": self.adam.state_dict(),
            "buffers": self.buffers,
            "variances": self.variances,
            "muon_step": self.muon_step,
        }

    def load_state_dict(self, state):
        self.adam.load_state_dict(state["adam"])
        for dst, src in zip(self.buffers, state["buffers"], strict=True):
            dst.copy_(src)
        for dst, src in zip(self.variances, state["variances"], strict=True):
            dst.copy_(src)
        self.muon_step = int(state["muon_step"])

    @torch.no_grad()
    def step(self, i, steps):
        warm, ramp = 30, 1000
        scale = min((i + 1) / warm, 1.0, .03 + .97 * (1.0 - i / max(steps - 1, 1)) / .45)
        for group in self.adam.param_groups:
            group["lr"] = group["peak"] * scale
        self.adam.step()

        beta = min(.95, .85 + i / ramp)
        lr = self.lr_muon * scale
        rng = torch.Generator().manual_seed((self.seed + self.muon_step) % 2**64)
        self.muon_step += 1

        for buf, var, ((kind, (m, n), e), ps) in zip(self.buffers, self.variances, self.groups.items(), strict=True):
            count = len(ps)
            if kind == "expert":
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

            # 2. Ortogonalización en lote (Q agrupado por cabezas aleatorias, tronco ns=5, expertos ns=3)
            ns = self.ns_experts if kind == "expert" else self.ns_trunk
            if kind == "q_proj":
                hd = n // self.heads
                n_groups = self.heads // self.qk_group
                orders = torch.stack([torch.randperm(self.heads, generator=rng) for _ in range(count)]).to(grad.device)
                q = direction.view(count, self.heads, hd, n)
                idx = orders[:, :, None, None].expand(count, self.heads, hd, n)
                groups = q.gather(1, idx).reshape(count * n_groups, self.qk_group * hd, n)
                orth = orthogonalize(groups, ns, self.refine).view(count, self.heads, hd, n)
                update = torch.empty_like(q).scatter_(1, idx, orth).view(count, m, n)
            else:
                update = orthogonalize(direction, ns, self.refine)

            # 3. Normalización NorMuon V5 (strength=0.25, suelo relativo 1e-4, conserva norma)
            columns = (kind != "q_proj") and (m > n)
            _normuon_scale(update, grad, var, beta2=self.beta2, strength=self.strength,
                           grad_stats=self.grad_stats, columns=columns)

            # 4. Escala probada de Cauce max(1, sqrt(m/n)) + decaimiento acoplado
            alpha = -lr * max(1.0, (m / n) ** 0.5)
            torch._foreach_mul_(ps, 1.0 - self.wd_muon * lr)
            if kind == "expert":
                torch._foreach_add_(ps, update.view(count, e, m, n).unbind(0), alpha=alpha)
            else:
                torch._foreach_add_(ps, update.unbind(0), alpha=alpha)
        return lr

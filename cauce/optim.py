"""Muon y Muon²-F V6 por grupos de igual forma, con AdamW para embeddings, escalas y copia."""
import math

import torch

NS = 5


def orthogonalize(update, steps=NS, refine=True):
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


class Optim:
    def __init__(self, model, batch=100, *, muon2f=False, ns_steps=NS, lr_matriz=None,
                 beta2=None, wd_matriz=0.1, adapt=0.05, max_ratio=0.02, qk_group=None,
                 refine=True, seed=101):
        self.libre = not model.config.tie_word_embeddings
        self.lexico = bool(model.config.pairs)
        self.muon2f = bool(muon2f)
        self.ns_steps = int(ns_steps)
        self.heads = model.config.hidden_size // model.config.head_dim
        self.qk_group = self.heads // 2 if qk_group is None else int(qk_group)
        if self.muon2f and (self.qk_group <= 0 or self.heads % self.qk_group):
            raise ValueError("--grupo-qk debe dividir el número de cabezas")
        if self.ns_steps < 1:
            raise ValueError("--ns-steps debe ser positivo")

        # LR de Muon²-F calibrado al RMS de actualización de Cauce (~0,00036 en Léxico).
        default_lr_mat = 0.0018 if self.lexico else 0.0025
        self.lr_matriz = default_lr_mat if lr_matriz is None else float(lr_matriz)
        # β₂ escalado al tamaño de lote para conservar el horizonte de ~1,28M tokens de V6 (0,95 a b=64).
        self.beta2 = (0.95 ** (batch / 64)) if beta2 is None else float(beta2)
        self.wd_matriz = float(wd_matriz)
        self.adapt = float(adapt)
        self.max_ratio = float(max_ratio)
        self.refine = bool(refine)
        self.seed = int(seed)
        self.muon_step = 0

        self.groups, adam = {}, {}
        for name, p in model.named_parameters():
            if p.ndim == 2 and name.startswith(("layers.", "read.")):
                key = ("qkv", tuple(p.shape)) if (self.muon2f and name.endswith(".qkv.weight")) else ("mat", tuple(p.shape))
                self.groups.setdefault(key, []).append(p)
            else:
                emb, head = (.007, .0014) if self.lexico else (.01, .002) if self.libre else (.0025, .0015)
                lr = .008 if p.ndim != 2 else emb if name == "tokens.weight" else head
                rates = (.006, .08) if name == "pairs.weight" else (lr, .1 if p.ndim == 2 else 0.)
                adam.setdefault(rates, []).append(p)
        self.adam = torch.optim.AdamW([dict(params=g, peak=lr, weight_decay=wd) for (lr, wd), g in adam.items()],
                                      betas=(.9, .96 ** (batch / 100)), fused=next(model.parameters()).is_cuda)

        self.buffers, self.row_vars, self.col_vars = [], [], []
        for (kind, (m, n)), ps in self.groups.items():
            if kind == "qkv":
                shape = (len(ps), 3, n, n)
            else:
                shape = (len(ps), m, n)
            self.buffers.append(ps[0].new_zeros(shape))
            if self.muon2f:
                self.row_vars.append(ps[0].new_zeros((*shape[:-1], 1)))
                self.col_vars.append(ps[0].new_zeros((*shape[:-2], 1, shape[-1])))

    def flops(self):
        total = 0
        for (kind, (m, n)), ps in self.groups.items():
            count = len(ps)
            if kind == "qkv":
                # Q y K agrupados en (heads // qk_group) bloques por matriz + V entera (n x n).
                n_groups = self.heads // self.qk_group
                group_rows = self.qk_group * (n // self.heads)
                total += count * (2 * n_groups * _ns_flops(group_rows, n, self.ns_steps)
                                  + _ns_flops(n, n, self.ns_steps))
            else:
                total += count * _ns_flops(m, n, self.ns_steps)
            if self.muon2f:
                # Cota superior para coseno adaptativo, varianzas fila/columna, precondicionamiento y tope.
                total += 25 * count * m * n
        return total

    def state_dict(self):
        state = {"adam": self.adam.state_dict(), "muon": self.buffers}
        if self.muon2f:
            state.update(row_vars=self.row_vars, col_vars=self.col_vars, muon_step=self.muon_step)
        return state

    def load_state_dict(self, state):
        self.adam.load_state_dict(state["adam"])
        for dst, src in zip(self.buffers, state["muon"], strict=True):
            dst.copy_(src)
        if self.muon2f:
            for dst, src in zip(self.row_vars, state["row_vars"], strict=True):
                dst.copy_(src)
            for dst, src in zip(self.col_vars, state["col_vars"], strict=True):
                dst.copy_(src)
            self.muon_step = int(state["muon_step"])

    def _step_muon_vanilla(self, beta, lr):
        for buf, ((_, (m, n)), ps) in zip(self.buffers, self.groups.items(), strict=True):
            grad = torch.stack([p.grad for p in ps])
            buf.lerp_(grad, 1 - beta)
            grad.lerp_(buf, beta)
            update = orthogonalize(grad, self.ns_steps, refine=False).float()
            torch._foreach_mul_(ps, 1 - .02 * lr)
            torch._foreach_add_(ps, update.unbind(), alpha=-lr * max(1., (m / n) ** .5))

    def _step_muon2f(self, beta, lr):
        rng = torch.Generator().manual_seed((self.seed + self.muon_step) % 2**64)
        self.muon_step += 1
        for buf, rvar, cvar, ((kind, (m, n)), ps) in zip(
            self.buffers, self.row_vars, self.col_vars, self.groups.items(), strict=True
        ):
            count = len(ps)
            w = torch.stack(ps)
            grad = torch.stack([p.grad for p in ps])
            if kind == "qkv":
                w = w.view(count, 3, n, n)
                grad = grad.view(count, 3, n, n)

            # 1. Momento Nesterov adaptativo por proyección (reduce beta si el gradiente se opone al historial).
            if self.adapt:
                dot = (grad * buf).sum(dim=(-2, -1), keepdim=True)
                g_norm = torch.linalg.vector_norm(grad, dim=(-2, -1), keepdim=True)
                b_norm = torch.linalg.vector_norm(buf, dim=(-2, -1), keepdim=True)
                cos = dot / (g_norm * b_norm).clamp_min(1e-30)
                eff = (beta + self.adapt * cos.clamp(-1.0, 0.0)).clamp_min(0.0)
            else:
                eff = beta
            buf.lerp_(grad, 1.0 - eff)
            direction = grad.lerp(buf, eff)

            # 2. Precondicionamiento factorizado fila/columna antes de Newton–Schulz (Muon²-F, ec. 16).
            sq = grad.square()
            rvar.lerp_(sq.mean(dim=-1, keepdim=True), 1.0 - self.beta2)
            cvar.lerp_(sq.mean(dim=-2, keepdim=True), 1.0 - self.beta2)
            mean = rvar.mean(dim=-2, keepdim=True).clamp_min(1e-30)
            direction.mul_((rvar / mean).clamp_min(1e-30).rsqrt_())
            direction.mul_(cvar.clamp_min(1e-30).rsqrt())

            # 3. Ortogonalización por grupos aleatorios de Q/K y V entera, con refinamiento final.
            if kind == "qkv":
                hd = n // self.heads
                n_groups = self.heads // self.qk_group
                orders = torch.stack([torch.randperm(self.heads, generator=rng) for _ in range(count)]).to(grad.device)
                qk = direction[:, :2].view(count, 2, self.heads, hd, n)
                idx = orders[:, None, :, None, None].expand(count, 2, self.heads, hd, n)
                groups = qk.gather(2, idx).reshape(count * 2 * n_groups, self.qk_group * hd, n)
                orth_qk = orthogonalize(groups, self.ns_steps, self.refine).view(count, 2, self.heads, hd, n)
                qk_out = torch.empty_like(qk).scatter_(2, idx, orth_qk).view(count, 2, n, n)
                v_out = orthogonalize(direction[:, 2], self.ns_steps, self.refine)
                update = torch.cat((qk_out, v_out.unsqueeze(1)), dim=1)
                gain = lr * 0.2 * math.sqrt(n)
            else:
                update = orthogonalize(direction, self.ns_steps, self.refine)
                gain = lr * 0.2 * math.sqrt(max(m, n))

            # 4. Límite relativo por proyección antes del decaimiento (evita saltos en el arranque).
            if self.max_ratio > 0 and gain > 0:
                u_norm = torch.linalg.vector_norm(update, dim=(-2, -1), keepdim=True)
                w_norm = torch.linalg.vector_norm(w, dim=(-2, -1), keepdim=True)
                limit = w_norm * (self.max_ratio / gain)
                target = torch.where(limit > 0, u_norm.minimum(limit), u_norm)
                update.mul_(target / u_norm.clamp_min(1e-30))

            if kind == "qkv":
                update = update.view(count, m, n)
            torch._foreach_mul_(ps, 1.0 - lr * self.wd_matriz)
            torch._foreach_add_(ps, update.unbind(0), alpha=-gain)

    @torch.no_grad()
    def step(self, i, steps):
        warm, ramp = (60, 2000) if self.libre else (100, 3000)
        if self.lexico:
            warm, ramp = 30, 1000
        scale = min((i + 1) / warm, 1., .03 + .97 * (1 - i / max(steps - 1, 1)) / .45)
        for group in self.adam.param_groups:
            group["lr"] = group["peak"] * scale
        self.adam.step()
        beta = min(.95, .85 + i / ramp)
        if self.muon2f:
            lr = self.lr_matriz * scale
            self._step_muon2f(beta, lr)
        else:
            lr = (.010 if self.lexico else .014) * scale
            self._step_muon_vanilla(beta, lr)
        return lr

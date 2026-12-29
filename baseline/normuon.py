"""NorMuon V4 con grupos QK, AdamW auxiliar y calendario WSD."""
import math

import torch


def orthogonalize(update, steps, refine=True):
    """Newton–Schulz quíntico de Muon. Calcula el Gram de menor tamaño."""
    tall = update.size(-2) > update.size(-1)
    x = update.mT if tall else update
    if x.is_cuda and torch.cuda.is_bf16_supported(including_emulation=False):
        x = x.bfloat16()
    norm = x.norm() if x.ndim == 2 else x.norm(dim=(-2, -1), keepdim=True)
    x = x / norm.clamp_min(1e-7)
    addmm = torch.addmm if x.ndim == 2 else torch.baddbmm
    for i in range(steps):
        # El último polinomio tiene punto fijo en 1 y derivadas primera y segunda nulas.
        if refine and i == steps - 1:
            a, b, c = 1.875, -1.25, 0.375
        else:
            a, b, c = 3.4445, -4.775, 2.0315
        gram = x @ x.mT
        poly = addmm(gram, gram, gram, beta=b, alpha=c)
        x = addmm(x, poly, x, beta=a)
    return (x.mT if tall else x).to(update.dtype)


def projection_norm(x):
    return torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True)


def momentum_direction(grad, buf, base, adapt):
    """Reduce el momento cuando el gradiente se opone al historial de la proyección."""
    if adapt:
        dot = (grad * buf).sum(dim=(-2, -1), keepdim=True)
        cosine = dot / (projection_norm(grad) * projection_norm(buf)).clamp_min(1e-30)
        momentum = (base + adapt * cosine.clamp(-1, 0)).clamp_min(0)
    else:
        momentum = base
    buf.lerp_(grad, 1 - momentum)
    return grad.lerp(buf, momentum), momentum


def scale_update(update, grad, variance, weight, group, gain):
    """Últimos dos ejes en orientación por filas. Cada proyección conserva su propia norma."""
    source = grad if group["grad_stats"] else update
    variance.lerp_(source.square().mean(dim=-1, keepdim=True), 1 - group["beta2"])
    target = projection_norm(update)
    if group["max_ratio"] and gain > 0:
        limit = projection_norm(weight) * (group["max_ratio"] / gain)
        # Una matriz inicializada a cero debe poder aprender.
        target = torch.where(limit > 0, target.minimum(limit), target)
    if group["strength"]:
        # Suelo relativo para evitar que canales casi inactivos dominen la dirección.
        floor = variance.mean(dim=-2, keepdim=True) * 1e-4
        denom = variance.maximum(floor).clamp_min_(1e-30).pow_(0.5 * group["strength"])
        update.div_(denom)
    update.mul_(target / projection_norm(update).clamp_min(1e-30))


def grouped_qkv(update, order, group_size, steps, refine=True):
    """Agrupa Q y K por separado y devuelve las filas en su orden original."""
    heads, width = order.numel(), update.size(1)
    qk, value = update.split([2 * width, width])
    by_head = qk.view(2, heads, width // heads, width)
    groups = by_head.index_select(1, order).view(-1, group_size * (width // heads), width)
    result = torch.empty_like(update)
    result[:2 * width].view_as(by_head).index_copy_(1, order, orthogonalize(groups, steps, refine).view_as(by_head))
    result[2 * width:] = orthogonalize(value, steps, refine)
    return result


class NorMuonV4(torch.optim.Optimizer):
    """Actualiza las matrices de los bloques con la escala RMS de Moonlight."""

    def __init__(self, blocks, *, lr, weight_decay, momentum, ns_steps, beta2, qk_group, seed,
                 strength, adapt, max_ratio, refine, grad_stats):
        heads = blocks[0].heads
        if qk_group <= 0 or heads % qk_group:
            raise ValueError("El tamaño del grupo QK debe dividir el número de cabezas")
        qkv = [block.qkv.weight for block in blocks]
        packed = set(qkv)
        other = [p for p in blocks.parameters() if p.ndim == 2 and p not in packed]
        # Q, K y V son proyecciones cuadradas aunque se almacenen juntas.
        groups = [{"params": other}, {"params": qkv, "heads": heads, "step": 0,
                                     "qk_group": qk_group, "seed": seed}]
        super().__init__(groups, {"lr": lr, "weight_decay": weight_decay, "momentum": momentum,
                                  "ns_steps": ns_steps, "beta2": beta2, "strength": strength,
                                  "adapt": adapt, "max_ratio": max_ratio, "refine": refine,
                                  "grad_stats": grad_stats})

    @torch.no_grad()
    def step(self, *, observer=None):
        for group in self.param_groups:
            lr, momentum = group["lr"], group["momentum"]
            heads = group.get("heads")
            if heads:
                # Cada rango de DDP genera las mismas particiones al reanudar.
                rng = torch.Generator().manual_seed((group["seed"] + group["step"]) % 2**64)
                group["step"] += 1
            for p in group["params"]:
                if heads:
                    order = torch.randperm(heads, generator=rng).to(p.device)
                if p.grad is None:
                    continue
                state = self.state[p]
                columns = not heads and p.size(0) > p.size(1)
                if not state:
                    state["momentum"] = torch.zeros_like(p)
                    state["variance"] = p.new_zeros((1, p.size(1)) if columns else (p.size(0), 1))
                # QKV se trata como un lote de tres matrices, sin copiar ni mezclar sus estadísticas.
                width = p.size(1)
                shape = (3, width, width) if heads else p.shape
                grad = p.grad.view(shape)
                buf = state["momentum"].view(shape)
                direction, effective = momentum_direction(grad, buf, momentum, group["adapt"])
                steps, refine = group["ns_steps"], group["refine"]
                if heads:
                    update = grouped_qkv(direction.view_as(p), order, group["qk_group"], steps, refine)
                else:
                    update = orthogonalize(direction, steps, refine)
                gain = lr * 0.2 * math.sqrt(width if heads else max(p.shape))
                if observer is not None:
                    before = observer.before(update, bool(heads))
                var = state["variance"]
                if columns:
                    scale_update(update.T, grad.T, var.T, p.T, group, gain)
                else:
                    scale_update(update.view(shape), grad, var.view(*shape[:-1], 1), p.view(shape), group, gain)
                if observer is not None:
                    observer.record(p, update, before, lr, gain, group["weight_decay"], effective)
                p.mul_(1 - lr * group["weight_decay"])
                p.add_(update, alpha=-gain)


def build_optimizers(net, *, lr, betas, weight_decay, matrix):
    """AdamW actualiza una sola vez el embedding compartido con la salida."""
    vectors = [p for p in net.parameters() if p.ndim == 1]
    return {
        "matrix": NorMuonV4(net.blocks, weight_decay=weight_decay, **matrix),
        "adamw": torch.optim.AdamW(
            [{"params": [net.emb.weight], "weight_decay": weight_decay},
             {"params": vectors, "weight_decay": 0.0}],
            lr=lr, betas=betas, fused=net.emb.weight.is_cuda),
    }


def schedule_step(opts, plan, step):
    """WSD con descenso lineal y rampa de momento durante el warmup."""
    total, config = plan["pasos"], plan["optim"]
    warm = max(int(total * plan["warmup"]), 1)
    remaining = total - step - 1

    def lr_at(peak, cooldown):
        decay = min(max(round(total * cooldown), 1), total - warm)
        if step < warm:
            return peak * (step + 1) / warm
        if remaining >= decay:
            return peak
        return peak * (plan["floor"] + (1 - plan["floor"]) * remaining / decay)

    start = plan["momento_inicial"]
    progress = min(step / max(warm - 1, 1), 1.0)
    momentum = start + (config["matrix"]["momentum"] - start) * progress
    for group in opts["matrix"].param_groups:
        group["lr"] = lr_at(config["matrix"]["lr"], plan["cooldown"])
        group["momentum"] = momentum
    for group in opts["adamw"].param_groups:
        group["lr"] = lr_at(config["lr"], plan["cooldown_adamw"])

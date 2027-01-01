"""Elegir kernels de entrenamiento en la GPU real sin consultar datos ni cambiar la semilla."""

import statistics
import time

import torch
from modeling_qwen_moe import (
    compiled_attention,
    document_blocks,
    document_offsets,
    grouped_experts_relu2,
    segmented_attention,
)


def check_close(reference, candidate):
    """Error relativo L2 por salida y por gradiente. Los ceros deben seguir a cero."""
    for a, b in zip(reference, candidate, strict=True):
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError("Forma o precisión distinta")
        diff = (a.float() - b.float()).norm()
        if not (diff <= 0.01 * a.float().norm() and diff.isfinite()):
            raise ValueError("Diferencia de salida o gradiente superior al 1 %")


def milliseconds(fn):
    # Incluir también los costes de lanzamiento en el host y las sincronizaciones.
    fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000 / 3)
    return statistics.median(samples)


def compare(name, reference, candidate, inputs, grad, previous):
    def run(fn):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = fn()
        return (y.detach(), *torch.autograd.grad(y, inputs, grad))

    check_close(run(reference), run(candidate))
    if previous is not None:
        return previous
    before = milliseconds(lambda: run(reference))
    after = milliseconds(lambda: run(candidate))
    print(f"{name} forward+backward: base {before:.2f} ms, candidato {after:.2f} ms", flush=True)
    return after < 0.95 * before


def expert_probe(c, micro, device, mm, previous):
    from ragged_mm import ragged_mm

    # Reparto desigual, con grupos vacíos y límites sin alinear.
    n = micro * c.max_position_embeddings * c.top_k
    e, d, h = c.num_experts, c.hidden_size, c.expert_size
    sizes = torch.arange(e, dtype=torch.float64).square()
    counts = (n * sizes / sizes.sum()).long()
    counts[-1] += n - counts.sum()
    counts = counts.to(device)
    x = torch.randn(n, d, device=device, dtype=torch.bfloat16, requires_grad=True)
    up = torch.empty(e, h, d, device=device).normal_(std=0.02).requires_grad_()
    down = torch.empty(e, d, h, device=device).normal_(std=0.02).requires_grad_()
    use = compare("MoE Triton", lambda: grouped_experts_relu2(x, counts, up, down, mm),
                  lambda: grouped_experts_relu2(x, counts, up, down, ragged_mm),
                  (x, up, down), torch.randn_like(x), previous)
    return ragged_mm if use else None


def attention_probe(c, micro, device, previous):
    t = c.max_position_embeddings
    ids = torch.full((micro, t), 2, dtype=torch.long, device=device)
    ids[::2, [0, 1, 150, 402, 999]] = c.eos_token_id
    doc = ids.eq(c.eos_token_id).cumsum(-1)
    offsets = document_offsets(ids, c.eos_token_id)
    q, k, v = [
        torch.randn(micro, t, heads, c.head_dim, device=device, dtype=torch.bfloat16)
        .transpose(1, 2).requires_grad_()
        for heads in (c.num_attention_heads, c.num_key_value_heads, c.num_key_value_heads)
    ]
    # Comprobar por separado la ventana local inclusiva y la causal completa.
    fast = torch.compile(segmented_attention, dynamic=False, fullgraph=True)
    for window in (c.swa_window, 0):
        mask = document_blocks(doc, window)
        if not compare(f"Flash varlen (ventana {window or t})",
                       lambda: compiled_attention()(q, k, v, block_mask=mask, enable_gqa=True),
                       lambda: fast(q, k, v, offsets, window), (q, k, v), torch.randn_like(q), previous):
            return False
    return True


def configure(net, cfg, device, mm, previous=None):
    """Reutilizar la decisión al reanudar, pero volver a comprobar la paridad."""
    def select(fn, name, *args):
        if previous is not None and not previous[name]:
            return None
        try:
            return fn(net.config, cfg["micro"], device, *args, None if previous is None else True)
        except Exception as exc:
            # Los compiladores de kernels tienen sus propias excepciones. Limitar
            # la recuperación a estas pruebas sintéticas, nunca al entrenamiento.
            if previous is not None:
                raise
            print(f"{name}: se conserva la ruta original ({str(exc)[:240]})", flush=True)
            return None

    with torch.random.fork_rng(devices=[device]):
        fast_mm = select(expert_probe, "triton", mm) if mm is not None else None
        packed = bool(select(attention_probe, "varlen"))
    for layer in net.layers:
        layer.moe.training_mm = fast_mm
    net.segmented_training = packed
    selected = {"triton": fast_mm is not None, "varlen": packed}
    if previous is not None and previous != selected:
        raise ValueError("No se pudieron recuperar los kernels de la ejecución guardada")
    cfg["kernels_v54"] = selected
    if fast_mm is not None:
        cfg["dispatch"] = "triton_ragged"
    if packed:
        cfg["sdpa"] = ["varlen_attn"]
    print("V5.4 kernels:", cfg["dispatch"], cfg["sdpa"], flush=True)

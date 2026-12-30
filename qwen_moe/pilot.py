"""Comparación corta, sin examen ni checkpoints puntuables. Ejecutar desde la raíz."""

import argparse
import json
import statistics
import time

import torch
from optim import NorMuonV5MoE, router_rate
from torch.nn.attention import SDPBackend, sdpa_kernel
from train import (
    ROOT,
    TOKENIZER,
    QwenMiniConfig,
    QwenMiniLM,
    T,
    backward_step,
    digest,
    rows,
)

# Mismos bloques para todos los brazos. Medimos la pérdida antes de cada actualización.
BATCH = 4
STEPS = 200
PROPOSAL = {
    "lr_experts": 0.008,
    "beta2": 0.98,
    "lr_ple": 0.0042,
    "lr_lexical": 0.010,
    "warmup": 0.01,
    "cooldown": 0.30,
    "taper": True,
    "aux": 0.001,
}
ARMS = {
    "original": {},
    "proposal": PROPOSAL,
    "fast": {**PROPOSAL, "lr_experts": 0.0125},
    "routing": {"aux": 0.001, "taper": True},
    "memory": {"lr_ple": 0.0042, "lr_lexical": 0.010},
    "schedule": {"warmup": 0.01, "cooldown": 0.30},
    "expert_low": {"lr_experts": 0.008},
    "expert_high": {"lr_experts": 0.0125},
    "balanced": {"lr_experts": 0.0125, "warmup": 0.01, "taper": True, "gamma": 0.003},
    "hybrid": {"lr_experts": 0.0125, "warmup": 0.01, "taper": True, "gamma": 0.003, "aux": 0.003},
    "gentle": {"taper": True, "gamma": 0.003, "aux": 0.003},
}


def trial(data, seed, name):
    settings = ARMS[name].copy()
    aux = settings.pop("aux", 0.01)
    gamma_peak = settings.pop("gamma", 0.001)
    torch.manual_seed(seed)
    device = torch.device("cuda")
    cfg = QwenMiniConfig(
        hidden_size=192,
        num_hidden_layers=3,
        num_attention_heads=3,
        num_key_value_heads=1,
        expert_size=160,
        aux_loss_coef=aux,
    )
    model = QwenMiniLM(cfg).to(device).train()
    # Conservamos las constantes de tiempo por actualización del lote nominal de 40.
    opt = NorMuonV5MoE(model, batch=40, seed=seed, **settings)
    losses, peaks, counts = [], [], []
    start = time.monotonic()
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        for i, batch in enumerate(data.split(BATCH)):
            model.zero_grad(set_to_none=True)
            loss = backward_step(
                model, batch, BATCH, 0, 1, device, torch.cuda.is_bf16_supported(including_emulation=False), aux
            )
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step(i, STEPS)
            gamma = router_rate(i + 1, STEPS, gamma_peak, opt.taper, opt.cooldown)
            load = model.update_router_bias(gamma, log=True)
            peaks.append(load["carga_max"])
            counts.append(min(load["activos_por_capa"]))
            losses.append(loss[0].item())
    result = {
        "arm": name,
        "seed": seed,
        "tokens": len(data) * T,
        "seconds": time.monotonic() - start,
        "tail_nll": statistics.mean(losses[-40:]),
        "last_half_nll": statistics.mean(losses[-100:]),
        "median_peak": statistics.median(peaks[-40:]),
        "min_experts": min(counts[-40:]),
    }
    print(json.dumps(result), flush=True)
    return dict(result, settings=ARMS[name], nll=losses, peak=peaks, experts=counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", choices=tuple(ARMS), nargs="+")
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()
    if digest(TOKENIZER) != "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55":
        raise ValueError("Tokenizador incorrecto")
    data = rows(STEPS * BATCH)
    out = ROOT / "resultados/qwen-pilot"
    out.mkdir(parents=True, exist_ok=True)
    for name in args.arms:
        result = trial(data, args.seed, name)
        (out / f"{name}-s{args.seed}.json").write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()

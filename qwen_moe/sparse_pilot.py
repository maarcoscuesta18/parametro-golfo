"""Selección V2 para A100 BF16. Solo usa filas del entrenamiento, sin puntuar el examen."""

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch
from optim import NorMuonV5MoE, router_rate
from torch.nn.attention import SDPBackend, sdpa_kernel
from train import (
    REV,
    TOKENIZER,
    V2,
    V2_TRIALS,
    QwenMiniConfig,
    QwenMiniLM,
    T,
    backward_step,
    digest,
    microbatch,
    rows,
    write_json,
)

BATCH = 40
STEPS = 216
UNIQUE = BATCH * STEPS
PROBE_ROWS = 400
BASE = "balanced_decay"


def require_a100():
    if not (
        torch.cuda.is_available()
        and "A100" in torch.cuda.get_device_name()
        and torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        raise RuntimeError("El ajuste requiere una A100 con BF16 nativo")


@torch.no_grad()
def probe(model, data, micro):
    model.eval()
    losses = []
    with torch.autocast("cuda", torch.bfloat16):
        for chunk in data.split(micro):
            xy = chunk.cuda().long()
            losses.append(model(xy[:, :-1], targets=xy[:, 1:]))
    return torch.stack(losses).mean().item()


def trial(train, unseen, name, seed, micro):
    settings = V2_TRIALS[name].copy()
    aux, gamma = settings.pop("aux"), settings.pop("gamma")
    torch.manual_seed(seed)
    device = torch.device("cuda")
    cfg = QwenMiniConfig(**V2, aux_loss_coef=aux)
    model = QwenMiniLM(cfg).to(device).train()
    opt = NorMuonV5MoE(model, batch=BATCH, seed=seed, **settings)
    batches = train.split(BATCH)
    losses, peaks, counts, grads = [], [], [], []
    start = time.monotonic()
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        for i in range(STEPS):
            model.zero_grad(set_to_none=True)
            loss = backward_step(model, batches[i], micro, 0, 1, device, True, aux)
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step(i, STEPS)
            rate = router_rate(i + 1, STEPS, gamma, opt.taper, opt.cooldown)
            load = model.update_router_bias(rate, log=True)
            losses.append(loss[0].item())
            grads.append(grad.item())
            peaks.append(load["carga_max"])
            counts.append(min(load["activos_por_capa"]))
            if (i + 1) % 50 == 0:
                print(
                    f"{name} s{seed} step {i + 1}/{STEPS} · train NLL {statistics.mean(losses[-50:]):.4f}",
                    flush=True,
                )
        model.zero_grad(set_to_none=True)
        fresh_loss = probe(model, unseen, micro)
    if not math.isfinite(fresh_loss):
        raise ValueError(f"{name} produjo una pérdida no finita")
    return {
        "arm": name,
        "seed": seed,
        "settings": V2_TRIALS[name],
        "unique_rows": UNIQUE,
        "repeated_rows": STEPS * BATCH - UNIQUE,
        "tokens": STEPS * BATCH * T,
        "probe_nll": fresh_loss,
        "train_nll": statistics.mean(losses),
        "median_peak": statistics.median(peaks),
        "min_experts": min(counts),
        "max_grad": max(grads),
        "seconds": time.monotonic() - start,
    }


def choose_recipe(run, seed):
    """Compara el mejor candidato con la receta anterior en dos semillas y bloques nuevos."""
    first = {name: run(name, seed, 0) for name in V2_TRIALS}
    candidates = [name for name, r in first.items() if name != BASE and r["min_experts"] == V2["num_experts"]]
    if not candidates:
        return {"recipe": BASE, "challenger": None, "delta_nll": [], "screen": first, "confirmation": []}
    best = min(candidates, key=lambda name: (first[name]["probe_nll"], first[name]["median_peak"]))
    pairs = [(first[BASE], first[best])]
    for k in (1, 2):
        other = (seed + 101 * k) % 2**32
        pairs.append((run(BASE, other, k), run(best, other, k)))
    delta = [trial["probe_nll"] - base["probe_nll"] for base, trial in pairs]
    coverage = all(r["min_experts"] == V2["num_experts"] for _, r in pairs)
    # Las dos confirmaciones deben mejorar por separado y la media global debe bajar.
    wins = coverage and max(delta[1:]) < 0 and statistics.mean(delta) < 0
    return {
        "recipe": best if wins else BASE,
        "challenger": best,
        "delta_nll": delta,
        "screen": first,
        "confirmation": pairs[1:],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--micro", type=int, default=20)
    parser.add_argument("--reuse-only", action="store_true", help="Exigir resultados completos sin entrenar")
    args = parser.parse_args()
    require_a100()
    micro = microbatch(BATCH, 1, args.micro)
    if digest(TOKENIZER) != "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55":
        raise ValueError("Tokenizador incorrecto")
    out = args.salida
    if args.reuse_only and not (out / "pilot.json").is_file():
        raise ValueError("No hay piloto para esta configuración. Ejecuta tune o elige balanced_decay.")
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "seed": args.seed,
        "micro": micro,
        "batch": BATCH,
        "steps": STEPS,
        "model": V2,
        "base": BASE,
        "revision": REV,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "precision": "bf16",
        "code": {
            p: digest(Path(__file__).with_name(p))
            for p in ("train.py", "sparse_pilot.py", "optim.py", "modeling_qwen_moe.py")
        },
    }
    manifest = out / "pilot.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != meta:
            raise ValueError("Pilotos incompatibles. Conserva el entorno o elige otra salida.")
    else:
        write_json(manifest, meta)
    data = None

    def run(name, seed, block):
        nonlocal data
        path = out / f"{name}-s{seed}.json"
        start = UNIQUE + block * PROBE_ROWS
        if path.exists():
            result = json.loads(path.read_text(encoding="utf-8"))
            if (result["arm"], result["seed"], result["probe_start"]) != (name, seed, start):
                raise ValueError(f"Resultado incompatible: {path.name}")
        else:
            if args.reuse_only:
                raise ValueError(f"Falta {path.name}. Ejecuta tune para completar el piloto.")
            if data is None:
                data = rows(UNIQUE + 3 * PROBE_ROWS)
            result = trial(data[:UNIQUE], data[start : start + PROBE_ROWS], name, seed, micro)
            result.update(probe_start=start, probe_rows=PROBE_ROWS)
            write_json(path, result)
        print(
            f"{name} s{seed} · probe NLL {result['probe_nll']:.5f} · peak {result['median_peak']:.2f}×"
            f" · min active {result['min_experts']}/{V2['num_experts']}",
            flush=True,
        )
        return result

    decision = choose_recipe(run, args.seed)
    write_json(out / "selection.json", dict(meta=meta, **decision))
    print("Selected", decision["recipe"], "· paired NLL differences", decision["delta_nll"], flush=True)


if __name__ == "__main__":
    main()

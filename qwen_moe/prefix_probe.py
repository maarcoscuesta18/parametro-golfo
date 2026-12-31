"""Diagnóstico en filas consecutivas de entrenamiento, sin pesos ni acceso al examen."""

import argparse
import json

import torch
from modeling_qwen_moe import PrefixMemory
from train import TOKENIZER, V52, boundary_rules, row_chunks


@torch.no_grad()
def probe(calibrated=False):
    size, valid, batch = 6000, 256, 60
    rows = torch.cat(list(row_chunks(0, size + valid)))
    memory = PrefixMemory(V52["prefix_bits"], 512, 1, calibrated)
    for start in range(0, size, batch):
        memory.observe(rows[start : start + batch], start)
    memory.eval()
    x, y = rows[size:, :-1], rows[size:, 1:]
    candidate, _, _, hit = memory.lookup(x)
    correct = hit & candidate.eq(y[:, :, None, None])
    report = {"filas_memoria": size, "filas_prueba": valid, "tokens_prueba": y.numel()}
    if calibrated:
        matrix = boundary_rules(TOKENIZER)
        a, b = rows[:, :-1], rows[:, 1:]
        rejected = (matrix[a, b // 8] >> (b % 8)) & 1
        report.update(pares_evaluados=b.numel(), pares_penalizados=rejected.sum().item())
    orders = (2, 3, 4) if calibrated else (2, 4)
    metrics = [(f"contexto_{k}", hit[:, :, j], correct[:, :, j]) for j, k in enumerate(orders)]
    metrics.append(("total", hit.flatten(2), correct.flatten(2)))
    for key, positions, matches in metrics:
        count = positions.any(-1).sum().item()
        success = matches.any(-1).sum().item()
        report[key] = {
            "con_candidato": count,
            "con_objetivo_entre_candidatos": success,
            "cobertura": count / y.numel(),
            "acierto_condicional": success / max(count, 1),
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v53", action="store_true")
    print(json.dumps(probe(parser.parse_args().v53), indent=2))

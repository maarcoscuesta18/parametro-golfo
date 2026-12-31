"""Diagnóstico en filas consecutivas de entrenamiento, sin pesos ni acceso al examen."""

import json

import torch
from modeling_qwen_moe import PrefixMemory
from train import V52, row_chunks


@torch.no_grad()
def probe():
    size, valid, batch = 6000, 256, 60
    rows = torch.cat(list(row_chunks(0, size + valid)))
    memory = PrefixMemory(V52["prefix_bits"], 512, 1)
    for start in range(0, size, batch):
        memory.observe(rows[start : start + batch], start)
    memory.eval()
    x, y = rows[size:, :-1], rows[size:, 1:]
    candidate, _, _, hit = memory.lookup(x)
    correct = hit & candidate.eq(y[:, :, None, None])
    report = {"filas_memoria": size, "filas_prueba": valid, "tokens_prueba": y.numel()}
    for key, positions, matches in (
        ("contexto_2", hit[:, :, 0], correct[:, :, 0]),
        ("contexto_4", hit[:, :, 1], correct[:, :, 1]),
        ("total", hit.flatten(2), correct.flatten(2)),
    ):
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
    print(json.dumps(probe(), indent=2))

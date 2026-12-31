"""Mide colisiones de bigramas en el prefijo oficial de entrenamiento sin modificar el modelo."""

import json

import numpy as np
import torch
import torch.nn.functional as F
from modeling_qwen_moe import lexical_v3
from train import V5, V51, rows


def collisions(keys, counts):
    unique, inverse, multiplicity = np.unique(keys, return_inverse=True, return_counts=True)
    shared = multiplicity[inverse] > 1
    return {
        "direcciones_distintas": len(unique),
        "bigramas_con_colision": int(shared.sum()),
        "fraccion_tokens_con_colision": float(counts[shared].sum() / counts.sum()),
    }


def probe(n=4096):
    # El banco 0 solo depende de los ID originales. Las demás formas no intervienen.
    forms = torch.arange(16384)[:, None].expand(-1, 2)
    pairs, old, new = [], [], []
    buckets = V51["buckets"]
    for ids in rows(n)[:, :-1].long().split(128):
        prev = F.pad(ids[:, :-1], (1, 0), value=1).masked_fill(ids == 1, 1)
        pairs.append(ids + (prev << 14))
        old.append(lexical_v3(ids, 1, V5["buckets"], forms, extended=True, ending_pair=True)[..., 0].clone())
        keys = lexical_v3(ids, 1, buckets, forms, paired=True)
        new.append(keys[..., 0] * buckets + keys[..., 1] % buckets)
    unique, indices, counts = np.unique(torch.cat(pairs).numpy(), return_index=True, return_counts=True)
    a = torch.cat(old).numpy().ravel()[indices]
    b = torch.cat(new).numpy().ravel()[indices]
    return {
        "filas": n,
        "bigramas_distintos": len(unique),
        "v5": collisions(a, counts),
        "v51": collisions(b, counts),
        "v51_izquierda": collisions(b // buckets, counts),
        "v51_derecha": collisions(b % buckets, counts),
    }


if __name__ == "__main__":
    print(json.dumps(probe(), indent=2))

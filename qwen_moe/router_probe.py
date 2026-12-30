"""Prueba sintética de carga. No entrena el modelo ni estima BPB."""

import torch
from modeling_qwen_moe import router_error


def simulate(seed):
    rng = torch.Generator().manual_seed(seed)
    bias = torch.zeros(2, 32)
    weights = torch.tensor([4.0] * 28 + [14.0] * 12).repeat_interleave(100)
    trace = []
    for step in range(400):
        scores = torch.randn(4000, 32, generator=rng) * 0.25
        scores[:, 0 if step < 200 else 1] += 0.35
        scores[2800:, 2] += 0.15
        indices = (scores + bias[:, None, :]).topk(3).indices.flatten(1)
        raw = torch.zeros_like(bias).scatter_add_(1, indices, torch.ones_like(indices, dtype=torch.float))
        weighted = torch.zeros_like(bias).scatter_add_(1, indices, weights.repeat_interleave(3).expand_as(indices))
        trace.append(torch.stack([x.amax(-1) / x.mean(-1) for x in (raw, weighted)]))
        bias[0] += 0.005 * (weighted[0].mean() - weighted[0]).sign()
        bias[1] += 0.005 * router_error(raw, weighted)[1]
    return torch.stack(trace)


if __name__ == "__main__":
    torch.set_num_threads(1)
    traces = torch.stack([simulate(seed) for seed in (101, 202, 303)])
    for start, stop in ((0, 50), (100, 200), (200, 250), (300, 400)):
        print(start, stop, "filas: real, ponderada. Columnas: signo, integral")
        print(traces[:, start:stop].mean((0, 1)))

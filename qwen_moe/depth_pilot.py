"""Comparación emparejada en CPU. Entrena en filas 0–95 y mide NLL en 96–127 del primer fichero."""

import json

import torch
from modeling_qwen_moe import QwenMiniConfig, QwenMiniLM
from optim import NorMuonV5MoE, router_rate
from train import (
    TOKENIZER,
    V51,
    backward_step,
    row_chunks,
    sync_router,
    token_forms,
    v5_schedule,
)
from transformers import PreTrainedTokenizerFast

STEPS = 96
PILOT = {
    **V51,
    "num_hidden_layers": 6,
    "head_dim": 8,
    "hidden_size": 64,
    "num_experts": 8,
    "expert_size": 24,
    "shared_size": 48,
    "memory_dim": 8,
    "ple_dim": 8,
    "buckets": 4096,
    "pointer_dim": 8,
    "aux_loss_coef": 0.005,
}


def paired(seed, samples, forms):
    models = []
    for depth in (False, True):
        torch.manual_seed(seed)
        net = QwenMiniLM(QwenMiniConfig(**(PILOT | {"depth_readout": depth})))
        net.forms.copy_(forms)
        opt = NorMuonV5MoE(
            net, batch=1, seed=seed, lr_muon=0.012, lr_experts=0.015, wd_muon=0.03, warmup=0.05, cooldown=0.4
        )
        models.append((net, opt))
    params = dict(models[1][0].named_parameters())
    if not all(torch.equal(p, params[k]) for k, p in models[0][0].named_parameters()):
        raise RuntimeError("Los pesos comunes no coinciden al inicio")
    for i, row in enumerate(samples[:STEPS]):
        for net, opt in models:
            torch.manual_seed(seed + i)
            net.zero_grad(set_to_none=True)
            z = v5_schedule(net, i, STEPS, 1, opt.cooldown)
            backward_step(net, row[None], 1, 0, 1, torch.device("cpu"), False, 0.005, with_lang=True, z_coef=z)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step(i, STEPS)
            sync_router(net, 1, router_rate(i + 1, STEPS, 0.005, False, opt.cooldown), False)
    with torch.no_grad():
        losses = []
        for net, _ in models:
            net.eval()
            losses.append(
                torch.stack([net.objective(x[:, :-1], x[:, 1:]) for x in samples[STEPS:, :-1].long().split(1)])
            )
    control, depth = losses
    return {
        "seed": seed,
        "last_nll": control.mean().item(),
        "depth_nll": depth.mean().item(),
        "delta_nats": (depth - control).mean().item(),
        "lower_rows": int((depth < control).sum()),
        "rows": len(depth),
    }


if __name__ == "__main__":
    torch.set_num_threads(5)
    data = torch.cat(list(row_chunks(0, STEPS + 32, with_lang=True)))
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(TOKENIZER), bos_token="<bos>", eos_token="<eos>", clean_up_tokenization_spaces=False
    )
    forms = token_forms(tok, extended=True)
    for seed in (101, 202, 303):
        print(json.dumps(paired(seed, data, forms)), flush=True)

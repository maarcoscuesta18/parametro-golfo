"""Ablación de diagnóstico en CPU con el prefijo oficial. No produce BPB oficial."""

import argparse
import json
import sys
import time

import torch
from modeling_qwen_moe import QwenMiniConfig, QwenMiniLM
from optim import NorMuonV5MoE
from train import TOKENIZER, V52, backward_step, row_chunks, token_forms, update_prefix, v5_schedule
from transformers import PreTrainedTokenizerFast


def small(seed, variant):
    settings = dict(
        V52, num_hidden_layers=4, hidden_size=64, head_dim=8, num_experts=8, top_k=3,
        expert_size=24, shared_size=48, memory_dim=8, ple_dim=8, buckets=4096,
        pointer_dim=8, prefix_bits=19, blend_075=0, aux_loss_coef=0.002,
    )
    torch.manual_seed(seed)
    control = QwenMiniLM(QwenMiniConfig(**settings))
    if variant == "v52":
        return control
    # Se aísla la parte neuronal. Las reglas de tokenización se prueban en prefix_probe.py.
    settings.update(v53=True, calibrated_prefix=variant != "residual", dual_residual=variant != "memory")
    torch.manual_seed(seed)
    candidate = QwenMiniLM(QwenMiniConfig(**settings))
    # Igualar los parámetros comunes. Solo difieren los módulos experimentales.
    with torch.no_grad():
        for k, p in candidate.named_parameters():
            if not k.startswith("prefix.") or variant == "residual":
                source = dict(control.named_parameters()).get(k)
                if source is not None:
                    p.copy_(source)
    return candidate


@torch.no_grad()
def measure(net, rows):
    net.eval()
    return torch.stack([net.objective(x[:, :-1], x[:, 1:]) for x in rows.long().split(1)])


def run(variant, seed, data, forms, steps):
    start = time.monotonic()
    print(f"{seed} {variant} · {steps} pasos", file=sys.stderr, flush=True)
    net = small(seed, variant)
    net.forms.copy_(forms)
    opt = NorMuonV5MoE(net, batch=1, seed=seed, lr_muon=0.012, lr_experts=0.015,
                       wd_muon=0.03, warmup=0.05, cooldown=0.30, ns_trunk=5, ns_experts=5)
    params = [v for v in net.state_dict().values() if v.is_floating_point()]
    slow, fast = [[p.clone() for p in params] for _ in range(2)]
    for i, batch in enumerate(data[:steps].split(1)):
        if i and i % 16 == 0:
            print(f"{seed} {variant} · {i}/{steps}", file=sys.stderr, flush=True)
        torch.manual_seed(seed + i)
        net.zero_grad(set_to_none=True)
        z = v5_schedule(net, i, steps, 1, opt.cooldown)
        backward_step(net, batch, 1, 0, 1, torch.device("cpu"), False, 0.002,
                      z_coef=z, with_lang=True, start_row=i)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step(i, steps)
        update_prefix(net, batch, i, "cpu")
        net.update_router_bias(0.005 if i < 0.9 * steps else 0)
        torch._foreach_lerp_(slow, params, 1 / (i + 1))
        torch._foreach_lerp_(fast, params, 10 / (i + 10))
    result = dict(variant=variant, seed=seed, steps=steps, validation=len(data)-steps)
    for name, state in (("raw", params), ("slow", slow), ("fast", fast)):
        if state is not params:
            torch._foreach_copy_(params, state)
        result[name] = measure(net, data[steps:, :-1]).mean().item()
    result["seconds"] = round(time.monotonic()-start, 1)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--variants", nargs="+", default=["v52", "memory"],
                        choices=["v52", "memory", "residual", "v53"])
    parser.add_argument("--seeds", nargs="+", default=[101], type=int)
    args = parser.parse_args()
    if not 1 <= args.steps <= 500000 - 16:
        parser.error("Se necesitan de 1 a 499984 pasos y 16 filas de validación sin repetir.")
    samples = torch.cat(list(row_chunks(0, args.steps + 16, with_lang=True)))
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(TOKENIZER), bos_token="<bos>", eos_token="<eos>")
    forms = token_forms(tokenizer, extended=True)
    for seed in args.seeds:
        for variant in args.variants:
            run(variant, seed, samples, forms, args.steps)

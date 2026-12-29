#!/usr/bin/env python3
"""Entrena NorMuon V4 en Parámetro golfo y exporta checkpoints GPT-NeoX para lm-eval."""
import argparse
import contextlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, PreTrainedTokenizerFast

if __package__:
    from .diagnostics import Diagnostics, trim_log
    from .model import GPT, n_params
    from .normuon import build_optimizers, schedule_step
else:
    from diagnostics import Diagnostics, trim_log
    from model import GPT, n_params
    from normuon import build_optimizers, schedule_step

ROOT = Path(__file__).resolve().parent.parent
DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
STAGES = {"minigolfo": {"tokens": 500_000_000, "flops": 3 * 10**17},
          "golfo": {"tokens": 2_000_000_000, "flops": 12 * 10**17}}
MODELS = {"baseline": {"layers": 12, "width": 768, "heads": 12, "mlp": 3072},
          "1b": {"layers": 19, "width": 2048, "heads": 32, "mlp": 8192}}
VOCAB, CTX, BATCH, SEED = 16384, 1000, 64, 101
BETAS, WEIGHT_DECAY, CLIP, WARMUP, FLOOR = (0.9, 0.95), 0.1, 1.0, 0.02, 0.1
CHECKPOINTS = (0.10, 0.25, 0.50, 0.75, 1.00)


def load_rows(count):
    """Bloques de 1.001 tokens en el orden de entrenamiento."""
    parts = []
    for i in range(4):
        path = hf_hub_download(DATASET, f"data/train-{i:05d}-of-00004.parquet", repo_type="dataset", revision=REVISION)
        col = pq.read_table(path, columns=["tokens"]).column("tokens").slice(0, count).combine_chunks()
        parts.append(col.flatten().to_numpy().reshape(-1, CTX + 1))
        count -= len(parts[-1])
        if count == 0:
            break
    if count:
        raise ValueError("faltan filas en el dataset")
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def save_hf(net, out, model):
    """Exporta a GPT-NeoX de Hugging Face junto con el tokenizador oficial."""
    layers, width, heads = model["layers"], model["width"], model["heads"]
    cfg = GPTNeoXConfig(
        vocab_size=VOCAB, hidden_size=width, num_hidden_layers=layers, num_attention_heads=heads,
        intermediate_size=model["mlp"], hidden_act="gelu", max_position_embeddings=CTX, use_parallel_residual=False,
        tie_word_embeddings=True, rope_theta=10000.0, rotary_pct=1.0, attention_bias=True, layer_norm_eps=1e-5,
        attention_dropout=0.0, hidden_dropout=0.0, bos_token_id=0, eos_token_id=1)
    sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    new = {"gpt_neox.embed_in.weight": sd["emb.weight"], "gpt_neox.final_layer_norm.weight": sd["ln.weight"],
           "gpt_neox.final_layer_norm.bias": sd["ln.bias"]}
    for i in range(layers):
        a, b = f"blocks.{i}.", f"gpt_neox.layers.{i}."
        for src, dst in [("ln1", "input_layernorm"), ("ln2", "post_attention_layernorm"), ("proj", "attention.dense"),
                         ("up", "mlp.dense_h_to_4h"), ("down", "mlp.dense_4h_to_h")]:
            for p in ("weight", "bias"):
                new[f"{b}{dst}.{p}"] = sd[f"{a}{src}.{p}"]
        for p in ("weight", "bias"):  # aquí el orden es [q|k|v] y GPT-NeoX lo quiere por cabeza
            t = sd[f"{a}qkv.{p}"]
            t = t.reshape(3, heads, width // heads, *t.shape[1:]).transpose(0, 1).reshape(t.shape)
            new[f"{b}attention.query_key_value.{p}"] = t.contiguous()
    hf = GPTNeoXForCausalLM(cfg)
    missing, unexpected = hf.load_state_dict(new, strict=False)
    hf.tie_weights()
    assert not unexpected and set(missing) <= {"embed_out.weight", "lm_head.weight"}, (missing, unexpected)
    hf.save_pretrained(out)
    tok = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
    PreTrainedTokenizerFast(tokenizer_file=str(tok), bos_token="<bos>", eos_token="<eos>",
                            clean_up_tokenization_spaces=False).save_pretrained(out)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--etapa", choices=STAGES, default="minigolfo")
    ap.add_argument("--modelo", choices=MODELS, default="baseline")
    ap.add_argument("--lr", type=float, help="LR máximo común (0.0012 en baseline, 0.0003 en 1b)")
    ap.add_argument("--lr-matriz", type=float, help="LR máximo de NorMuon antes del ajuste RMS")
    ap.add_argument("--grupo-qk", type=int, help="cabezas por grupo en Q y K (la mitad por defecto)")
    ap.add_argument("--momento-inicial", type=float, default=0.90)
    ap.add_argument("--momento-matriz", type=float, default=0.95, help="momento tras el warmup")
    ap.add_argument("--beta2-matriz", type=float, default=0.95, help="β₂ del segundo momento de NorMuon")
    ap.add_argument("--strength", type=float, default=0.5, help="intensidad del escalado adaptativo")
    ap.add_argument("--adapt", type=float, default=0.05, help="reducción máxima del momento por oposición")
    ap.add_argument("--max-ratio", type=float, default=0.02, help="límite relativo por proyección (0 desactiva)")
    ap.add_argument("--refine", type=int, choices=(0, 1), default=1, help="refinar el último paso de Newton–Schulz")
    ap.add_argument("--grad-stats", type=int, choices=(0, 1), default=1, help="estadísticas del gradiente (0 usa la actualización)")
    ap.add_argument("--cooldown-adamw", type=float, default=0.50, help="fracción de descenso de AdamW")
    ap.add_argument("--ns-steps", type=int, default=5, help="iteraciones de Newton–Schulz")
    ap.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    ap.add_argument("--cooldown", type=float, default=0.40, help="fracción de descenso lineal de WSD")
    ap.add_argument("--batch", type=int, default=BATCH, help="filas globales de 1.000 tokens por paso")
    ap.add_argument("--semilla", type=int, default=SEED)
    ap.add_argument("--salida", type=Path)
    ap.add_argument("--microbatch", type=int, help="por GPU (16 en baseline, 1 en 1b)")
    ap.add_argument("--pasos", type=int, help="prueba corta con este número de pasos")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--diagnostics-every", type=int, default=0, help="intervalo de muestreo en pasos (0 desactiva)")
    ap.add_argument("--plan", action="store_true", help="muestra la configuración sin descargar datos ni entrenar")
    args = ap.parse_args(argv)
    if args.diagnostics_every < 0:
        ap.error("--diagnostics-every debe ser no negativo")
    heads = MODELS[args.modelo]["heads"]
    default_lr = 1.2e-3 if args.modelo == "baseline" else 3e-4
    if args.lr is None:
        args.lr = default_lr
    if args.grupo_qk is None:
        args.grupo_qk = heads // 2
    if args.microbatch is None:
        args.microbatch = 16 if args.modelo == "baseline" else 1

    if args.grupo_qk <= 0 or heads % args.grupo_qk:
        ap.error("--grupo-qk debe ser un divisor positivo del número de cabezas")
    if any(not 0 <= x < 1 for x in (args.momento_matriz, args.momento_inicial, args.beta2_matriz)):
        ap.error("los momentos y β₂ deben estar en [0, 1)")
    if args.ns_steps < 1 or args.batch < 1:
        ap.error("--ns-steps y --batch deben ser positivos")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        ap.error("--weight-decay debe ser finito y no negativo")
    if any(not 0 < v <= 1 - WARMUP for v in (args.cooldown, args.cooldown_adamw)):
        ap.error("los descensos deben estar en (0, 0.98]")
    if any(not 0 <= v <= 1 for v in (args.strength, args.adapt, args.max_ratio)):
        ap.error("--strength, --adapt y --max-ratio deben estar en [0, 1]")
    if any(not math.isfinite(x) or x <= 0 for x in (args.lr, args.lr_matriz) if x is not None):
        ap.error("el learning rate debe ser positivo y finito")
    if args.microbatch <= 0:
        ap.error("--microbatch debe ser positivo")
    if args.salida is None:
        args.salida = ROOT / "resultados" / args.modelo / args.etapa / run_name(args, default_lr)
    return args


def run_name(args, default_lr):
    name = f"normuon-v4-s{args.semilla}"
    changes = [("qk", args.grupo_qk, MODELS[args.modelo]["heads"] // 2),
               ("m", args.momento_matriz, 0.95), ("lr", args.lr, default_lr),
               ("mat", args.lr_matriz, None), ("b", args.batch, BATCH),
               ("wd", args.weight_decay, WEIGHT_DECAY), ("ns", args.ns_steps, 5),
               ("beta", args.beta2_matriz, 0.95), ("mi", args.momento_inicial, 0.90),
               ("wsd", args.cooldown, 0.40), ("adam", args.cooldown_adamw, 0.50),
               ("s", args.strength, 0.5), ("a", args.adapt, 0.05), ("cap", args.max_ratio, 0.02),
               ("ref", args.refine, 1), ("grad", args.grad_stats, 1)]
    name += "".join(f"-{k}{v}" for k, v, default in changes if v != default)
    if args.pasos is not None:
        name += f"-p{args.pasos}"
    return name


def training_plan(args):
    model, stage = MODELS[args.modelo], STAGES[args.etapa]
    with torch.device("meta"):
        params = n_params(GPT(VOCAB, context=CTX, **model))
    limit = min(stage["tokens"], stage["flops"] // (6 * params)) // (args.batch * CTX)
    total = limit if args.pasos is None else args.pasos
    if not 1 <= total <= limit:
        raise ValueError(f"--pasos debe estar entre 1 y {limit} para este modelo y etapa")
    tokens = total * args.batch * CTX
    # En pruebas de muy pocos pasos, conservar el último corte de cada paso.
    cuts = {round(total * f): f"ck_{round(f * 100):03d}" for f in CHECKPOINTS if round(total * f)}
    if args.pasos is None and len(cuts) != len(CHECKPOINTS):
        raise ValueError("--batch demasiado grande para conservar los cinco cortes del presupuesto")
    matrix = {"lr": args.lr_matriz or args.lr, "momentum": args.momento_matriz,
              "ns_steps": args.ns_steps, "beta2": args.beta2_matriz,
              "strength": args.strength, "adapt": args.adapt, "max_ratio": args.max_ratio,
              "refine": args.refine, "grad_stats": args.grad_stats,
              "qk_group": args.grupo_qk, "seed": args.semilla}
    return {
        "etapa": args.etapa, "parcial": args.pasos is not None, "semilla": args.semilla,
        "modelo": args.modelo, "arquitectura": model, "parametros": params, "parametros_activos": params,
        "pasos": total, "tokens": tokens, "flops_6nd": 6 * params * tokens,
        "checkpoints": {name: step for step, name in cuts.items()},
        "batch": args.batch, "contexto": CTX, "optimizador": "normuon-v4",
        "optim": {"lr": args.lr, "betas": BETAS, "weight_decay": args.weight_decay, "matrix": matrix},
        "cooldown_adamw": args.cooldown_adamw, "schedule": "wsd", "warmup": WARMUP, "floor": FLOOR, "cooldown": args.cooldown,
        "momento_inicial": args.momento_inicial, "clip": CLIP, "dataset": DATASET, "revision": REVISION,
    }


def restore(state, plan, net, opts):
    if state.get("plan") != plan:
        raise ValueError("resume.pt de otra configuración, usa otra carpeta")
    net.load_state_dict(state["model"])
    for key, opt in opts.items():
        opt.load_state_dict(state["optimizers"][key])


def main():
    args = parse_args()
    plan = training_plan(args)
    if args.plan:
        print(json.dumps({**plan, "microbatch": args.microbatch, "salida": str(args.salida),
                          "diagnostics_every": args.diagnostics_every}, indent=2))
        return

    world, local = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("LOCAL_RANK", "0"))
    batch_size = plan["batch"]
    if batch_size % world:
        raise SystemExit("--batch debe ser múltiplo del número de GPU")
    torch.cuda.set_device(local)
    # DDP replica parámetros, gradientes y al menos un momento FP32 por GPU.
    minimum = plan["parametros"] * 12
    if minimum > torch.cuda.get_device_properties(local).total_memory:
        raise SystemExit(f"Se necesitan al menos {minimum / 2**30:.1f} GiB por GPU sin contar activaciones.")
    if world > 1:
        dist.init_process_group("nccl")
    rank = dist.get_rank() if world > 1 else 0
    main_rank = rank == 0
    total = plan["pasos"]
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    plan["precision"] = "bf16" if bf16 else "fp32"

    torch.manual_seed(args.semilla)
    torch.set_float32_matmul_precision("high")
    net = GPT(VOCAB, context=CTX, **plan["arquitectura"]).cuda()
    ddp = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local]) if world > 1 else None
    forward = ddp or net
    if not args.no_compile:
        forward = torch.compile(forward)
    opts = build_optimizers(net, **plan["optim"])

    out = args.salida
    if main_rank:
        out.mkdir(parents=True, exist_ok=True)
    start, elapsed, resume = 0, 0.0, out / "resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        restore(state, plan, net, opts)
        start, elapsed = state["step"], state["elapsed"]
        del state
    if start == total:
        print("Ejecución ya completada", out)
        if world > 1:
            dist.destroy_process_group()
        return
    diagnostics = None
    if main_rank:
        if args.diagnostics_every:
            diagnostics = Diagnostics(net, out, args.diagnostics_every)
        config = out / "config.json"
        if config.exists() and not resume.exists():
            previous = json.loads(config.read_text(encoding="utf-8"))
            if previous != json.loads(json.dumps(plan)) or (out / "resumen.json").exists():
                raise ValueError("Carpeta ocupada sin resume.pt compatible, usa otra carpeta")
        if resume.exists() or config.exists():
            for name in ("log.jsonl", "diagnostics.jsonl"):
                trim_log(out / name, start)
        config.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    rows = load_rows(total * batch_size)
    cuts = {step: name for name, step in plan["checkpoints"].items()}
    t0 = mark = time.time()
    window, steps_in_window = torch.zeros((), device="cuda"), 0

    for step in range(start, total):
        batch = torch.from_numpy(rows[step * batch_size : (step + 1) * batch_size].astype(np.int64))
        schedule_step(opts, plan, step)
        for opt in opts.values():
            opt.zero_grad(set_to_none=True)
        chunks = batch[rank::world].split(args.microbatch)
        for i, chunk in enumerate(chunks):
            chunk = chunk.cuda(non_blocking=True)
            sync = ddp.no_sync() if ddp is not None and i < len(chunks) - 1 else contextlib.nullcontext()
            with sync:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                    logits = forward(chunk[:, :-1])
                    loss = F.cross_entropy(logits.float().flatten(0, 1), chunk[:, 1:].flatten())
                (loss * len(chunk) / len(batch) * world).backward()
            window += loss.detach() * len(chunk) / len(batch)
        done, steps_in_window = step + 1, steps_in_window + 1
        grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
        observer = diagnostics.sample(done, total) if diagnostics else None
        opts["matrix"].step(observer=observer)
        opts["adamw"].step()
        if observer:
            observer.flush(done, done * batch_size * CTX, grad_norm, opts)
        if done % 25 == 0 or done == total:
            mean = window.clone()
            if world > 1:
                dist.all_reduce(mean)
            mean = mean.item() / steps_in_window
            if not math.isfinite(mean):
                raise RuntimeError(f"pérdida no finita en el paso {done}")
            tps = steps_in_window * batch_size * CTX / (time.time() - mark)
            line = {"paso": done, "tokens": done * batch_size * CTX, "perdida": round(mean, 4),
                    "lr": opts["adamw"].param_groups[0]["lr"], "tokens_por_s": round(tps),
                    "lr_matriz": opts["matrix"].param_groups[0]["lr"],
                    "momento_base": opts["matrix"].param_groups[0]["momentum"]}
            if main_rank:
                with (out / "log.jsonl").open("a") as log:
                    print(json.dumps(line), file=log)
                print(line, flush=True)
            window, steps_in_window, mark = torch.zeros((), device="cuda"), 0, time.time()
        if done in cuts and main_rank:
            save_hf(net, out / cuts[done], plan["arquitectura"])
            torch.save({"model": net.state_dict(), "optimizers": {k: o.state_dict() for k, o in opts.items()},
                        "plan": plan, "step": done,
                        "elapsed": elapsed + time.time() - t0}, resume)
            print("checkpoint", done * batch_size * CTX, flush=True)

    if main_rank:
        seconds = elapsed + time.time() - t0
        summary = {
            **plan, "microbatch": args.microbatch, "gpus": world, "gpu": torch.cuda.get_device_name(),
            "segundos": round(seconds, 3), "horas_gpu": round(seconds * world / 3600, 6),
            "tokens_por_s": round(plan["tokens"] / seconds), "vram_max_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "torch": torch.__version__, "diagnostics_every": args.diagnostics_every,
        }
        (out / "resumen.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(summary, flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

"""Entrena Cauce (con Muon o Muon²-F V6) en una GPU con el prefijo oficial de MiniGolfo."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizerFast

from modeling_cauce import CauceConfig, CauceLM
from optim import NS, Optim

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
DATA = "rubenfb23/parametro-golfo-train"
REV = "afaac338583a34e7437504a26f2bfb12f7424285"
T = 1000


def plan(libre, lexico=False):
    batch = 25 if lexico else 50 if libre else 100
    steps = 500000 // batch
    return batch, steps, {steps * p // 100: p for p in (10, 25, 50, 75, 100)}


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows():
    p = hf_hub_download(DATA, "data/train-00000-of-00004.parquet", repo_type="dataset", revision=REV)
    if digest(p) != "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766":
        raise ValueError("Parquet incorrecto")
    col = pq.read_table(p, columns=["tokens"]).column(0).combine_chunks()
    return torch.from_numpy(col.flatten().to_numpy().reshape(500000, T + 1).astype("int32"))


def budget(model, opt):
    c = model.config
    n = sum(p.numel() for p in model.parameters())
    batch, steps, _ = plan(not c.tie_word_embeddings, c.pairs)
    tokens = batch * T * steps
    # QK y AV causales, más QK de copia densa antes de enmascarar.
    attn = (T + 1) * c.hidden_size * c.num_hidden_layers + T * c.pointer
    # La tabla de entrada independiente se indexa. La matriz de salida sí se multiplica.
    lookup = 0 if c.tie_word_embeddings else model.tokens.weight.numel()
    if c.pairs:
        lookup += model.pairs.weight.numel()
    parts = dict(modelo=6 * (n - lookup) * tokens, atencion=6 * attn * tokens, muon=opt.flops() * steps)
    if c.pairs:
        parts.update(ema=3 * n * steps, indices=16 * tokens)
    if max(6 * n * tokens, sum(parts.values())) > 3 * 10**17 or tokens > 500_000_000:
        raise ValueError("Fuera del presupuesto de MiniGolfo")
    return dict(parametros=n, activos=n, tokens=tokens, flops_6nd=6 * n * tokens, flops=sum(parts.values()), desglose=parts)


def configuration(libre, lexico=False):
    extra = dict(intermediate_size=2176, pairs=65536) if lexico else {}
    return CauceConfig(tie_word_embeddings=not libre, xsa=libre, gated=libre, **extra)


def optim_kwargs(opt):
    if not opt.muon2f:
        return {"optimizador": "muon", "ns_steps": opt.ns_steps}
    return {
        "optimizador": "muon2-f",
        "ns_steps": opt.ns_steps,
        "lr_matriz": opt.lr_matriz,
        "beta2": opt.beta2,
        "wd_matriz": opt.wd_matriz,
        "adapt": opt.adapt,
        "max_ratio": opt.max_ratio,
        "grupo_qk": opt.qk_group,
        "refine": opt.refine,
    }


def make_cfg(net, opt, *, seed, batch_size, micro, steps, compile_blocks, libre, lexico, gpu, torch_ver, precision):
    return dict(
        semilla=seed, lote=batch_size, micro=micro, contexto=T, pasos=steps, compilar=compile_blocks,
        libre=libre, lexico=lexico, precision=precision, **optim_kwargs(opt),
        dataset=DATA, revision=REV, gpu=gpu, torch=torch_ver,
        codigo={f: digest(Path(__file__).with_name(f)) for f in ("train.py", "modeling_cauce.py", "optim.py")},
        **budget(net, opt),
    )


def train(out, seed, micro, stop, compile_blocks, libre, lexico, *, muon2f=False, opt_cfg=None, plan_only=False):
    batch_size, steps, cuts = plan(libre, lexico)
    stop = steps if stop is None else stop
    if micro < 1 or batch_size % micro or not 1 <= stop <= steps:
        raise ValueError("Microlote o paso final inválido")
    opt_cfg = dict(opt_cfg or {})

    if plan_only:
        with torch.device("meta"):
            net = CauceLM(configuration(libre, lexico))
            opt = Optim(net, batch_size, muon2f=muon2f, seed=seed, **opt_cfg)
            cfg = make_cfg(net, opt, seed=seed, batch_size=batch_size, micro=micro, steps=steps,
                           compile_blocks=compile_blocks, libre=libre, lexico=lexico,
                           gpu="meta", torch_ver=str(torch.__version__), precision="bf16")
        cfg["salida"] = str(out)
        cfg["hasta"] = stop
        print(json.dumps(cfg, indent=2), flush=True)
        return cfg

    if digest(TOKENIZER) != "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55":
        raise ValueError("Tokenizador incorrecto")
    tok = PreTrainedTokenizerFast(tokenizer_file=str(TOKENIZER), bos_token="<bos>", eos_token="<eos>",
                                  clean_up_tokenization_spaces=False)
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    precision = "bf16" if bf16 else "fp32"
    torch.set_float32_matmul_precision("high")
    data = rows()
    torch.manual_seed(seed)
    net = CauceLM(configuration(libre, lexico)).cuda().train()
    ema = {k: v.clone() for k, v in net.state_dict().items()} if lexico else None
    opt = Optim(net, batch_size, muon2f=muon2f, seed=seed, **opt_cfg)
    cfg = make_cfg(net, opt, seed=seed, batch_size=batch_size, micro=micro, steps=steps,
                   compile_blocks=compile_blocks, libre=libre, lexico=lexico,
                   gpu=torch.cuda.get_device_name(), torch_ver=str(torch.__version__), precision=precision)
    out.mkdir(exist_ok=True, parents=True)
    resume, log = out / "resume.pt", out / "log.jsonl"
    start, elapsed = 0, 0.
    if (out / "resumen.json").exists():
        raise FileExistsError("La ejecución ya terminó")
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", mmap=True, weights_only=True)
        if saved["cfg"] != cfg:
            raise ValueError("Reanudación incompatible")
        net.load_state_dict(saved["model"])
        if lexico:
            ema = {k: v.cuda() for k, v in saved["ema"].items()}
        if "opt" in saved:
            opt.load_state_dict(saved["opt"])
        else:
            opt.load_state_dict({"adam": saved["adam"], "muon": saved["muon"]})
        start, elapsed = saved["step"], saved["elapsed"]
        del saved
    if log.exists() and log.stat().st_size and json.loads(log.read_text().splitlines()[-1])["paso"] != start:
        raise ValueError("El registro no termina en el paso de reanudación")
    if start >= stop:
        raise ValueError("El paso final debe ser posterior al guardado")
    if compile_blocks:
        for layer in net.layers:
            layer.compile(dynamic=False)
    print(json.dumps(cfg), flush=True)
    params = list(net.state_dict().values())
    (out / "receta.json").write_text(json.dumps(cfg, indent=2))
    t0 = time.monotonic() - elapsed
    with log.open("a", buffering=1) as stream:
        for i in range(start, stop):
            step = i + 1
            net.zero_grad(set_to_none=True)
            loss = torch.zeros((), device="cuda")
            for chunk in data[i * batch_size : step * batch_size].split(micro):
                batch = chunk.to("cuda", dtype=torch.long, non_blocking=True)
                with torch.autocast("cuda", torch.bfloat16, enabled=bf16):
                    part = net.objective(batch[:, :-1], batch[:, 1:]) * (micro / batch_size)
                part.backward()
                loss += part.detach()
            grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            lr = opt.step(i, steps)
            if lexico:
                torch._foreach_lerp_(list(ema.values()), params, max(1 / step, .005))
            if step <= 3 or step % 25 == 0 or step in cuts or step == stop:
                torch.cuda.synchronize()
                elapsed = time.monotonic() - t0
                rec = dict(paso=step, tokens=step * batch_size * T, perdida=loss.item(), grad=grad.item(), lr=lr,
                           segundos=elapsed, vram_gib=torch.cuda.max_memory_allocated() / 2**30)
                line = json.dumps(rec, allow_nan=False)
                print(line, file=stream)
                print(line, flush=True)
            if step in cuts or step == stop:
                name = f"ck_{cuts[step]:03d}" if step in cuts else f"prueba_{step}"
                tmp = out / (name + ".tmp")
                net.save_pretrained(tmp, state_dict=ema)
                tok.save_pretrained(tmp)
                tmp.rename(out / name)
                if step != steps:
                    torch.save(dict(cfg=cfg, step=step, elapsed=elapsed, model=net.state_dict(), ema=ema,
                                    opt=opt.state_dict()), out / "resume.tmp")
                    (out / "resume.tmp").replace(resume)
                print("checkpoint", name, flush=True)
    if stop == steps and start < stop:
        summary = dict(**cfg, segundos=elapsed, horas_gpu=elapsed / 3600, tokens_por_s=round(cfg["tokens"] / elapsed),
                       vram_max_gib=max(json.loads(line)["vram_gib"] for line in log.read_text().splitlines()))
        (out / "resumen.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--semilla", type=int, default=101)
    ap.add_argument("--micro", type=int)
    ap.add_argument("--hasta", type=int)
    ap.add_argument("--libre", action="store_true")
    ap.add_argument("--lexico", action="store_true")
    ap.add_argument("--muon2f", action="store_true", help="usa Muon²-F V6 (precondicionamiento factorizado + QK agrupado)")
    ap.add_argument("--ns-steps", type=int, default=NS)
    ap.add_argument("--lr-matriz", type=float, help="LR máximo de Muon²-F (0.0018 por defecto en Léxico)")
    ap.add_argument("--beta2", type=float, help="β₂ de Muon²-F (por defecto 0.95^(batch/64))")
    ap.add_argument("--wd-matriz", type=float, default=0.1)
    ap.add_argument("--adapt", type=float, default=0.05)
    ap.add_argument("--max-ratio", type=float, default=0.02)
    ap.add_argument("--grupo-qk", type=int)
    ap.add_argument("--sin-refinar", action="store_true")
    ap.add_argument("--plan", action="store_true", help="imprime la configuración y FLOPs sin descargar datos ni entrenar")
    ap.add_argument("--salida", type=Path)
    ap.add_argument("--sin-compilar", action="store_true")
    args = ap.parse_args()
    name = "cauce-lexico" if args.lexico else "cauce-libre" if args.libre else "cauce"
    if args.muon2f:
        name += "-muon2f"
    micro = args.micro if args.micro is not None else 25 if args.lexico else 50
    opt_cfg = dict(ns_steps=args.ns_steps, lr_matriz=args.lr_matriz, beta2=args.beta2,
                   wd_matriz=args.wd_matriz, adapt=args.adapt, max_ratio=args.max_ratio,
                   qk_group=args.grupo_qk, refine=not args.sin_refinar)
    train(args.salida or ROOT / f"resultados/{name}/s{args.semilla}", args.semilla, micro,
          args.hasta, not args.sin_compilar, args.libre or args.lexico, args.lexico,
          muon2f=args.muon2f, opt_cfg=opt_cfg, plan_only=args.plan)

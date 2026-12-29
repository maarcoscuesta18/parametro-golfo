"""Entrena Cauce-MoE con 100% NorMuon V5 en MiniGolfo (500M tokens, <= 3e17 FLOPs)."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizerFast

from modeling_cauce_moe import CauceMoEConfig, CauceMoELM
from optim import NorMuonV5MoE

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
DATA = "rubenfb23/parametro-golfo-train"
REV = "afaac338583a34e7437504a26f2bfb12f7424285"
T = 1000


def plan(batch=25):
    if 500_000 % batch:
        raise ValueError("--lote debe dividir 500.000")
    steps = 500_000 // batch
    return batch, steps, {steps * p // 100: p for p in (10, 25, 50, 75, 100)}


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows():
    p = hf_hub_download(DATA, "data/train-00000-of-00004.parquet", repo_type="dataset", revision=REV)
    if digest(p) != "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766":
        raise ValueError("Parquet incorrecto")
    col = pq.read_table(p, columns=["tokens"]).column(0).combine_chunks()
    return torch.from_numpy(col.flatten().to_numpy().reshape(500_000, T + 1).astype("int32"))


def param_counts(model):
    c = model.config
    total = sum(p.numel() for p in model.parameters())
    inactive_experts = c.num_experts - c.top_k
    inactive = sum(
        inactive_experts * 2 * c.hidden_size * c.expert_size
        for _ in model.layers
    )
    return total, total - inactive


def budget(model, opt, batch=25):
    c = model.config
    n_total, n_active = param_counts(model)
    _, steps, _ = plan(batch)
    tokens = batch * T * steps
    ptr_total = c.pointer_heads * c.pointer_dim
    # QK y AV causales en las L capas + QK de copia densa de todas las cabezas del puntero.
    attn = (T + 1) * c.hidden_size * c.num_hidden_layers + T * ptr_total
    # Tablas de entrada indexadas (tokens y pares); la cabeza de salida sí se multiplica.
    lookup = model.tokens.weight.numel() + (model.pairs.weight.numel() if c.pairs else 0)
    parts = dict(
        modelo=6 * (n_active - lookup) * tokens,
        atencion=6 * attn * tokens,
        normuon_v5=opt.flops() * steps,
        ema=3 * n_total * steps,
        indices=16 * tokens,
    )
    flops_6nd_activos = 6 * n_active * tokens
    flops_total = sum(parts.values())
    if max(flops_6nd_activos, flops_total) > 3 * 10**17 or tokens > 500_000_000:
        raise ValueError(f"Fuera del presupuesto de MiniGolfo: 6ND_act={flops_6nd_activos:.3e}, total={flops_total:.3e}")
    return dict(
        parametros=n_total, activos=n_active, tokens=tokens,
        flops_6nd_activos=flops_6nd_activos, flops=flops_total, desglose=parts,
    )


def make_cfg(net, opt, *, seed, batch_size, micro, steps, compile_attn, gamma, gpu, torch_ver, precision):
    c = net.config
    return dict(
        arquitectura="cauce-moe", semilla=seed, lote=batch_size, micro=micro, contexto=T, pasos=steps,
        compilar=compile_attn, precision=precision,
        capas=c.num_hidden_layers, cabezas=c.num_attention_heads, kv_cabezas=c.num_key_value_heads,
        shared_size=c.shared_size, num_experts=c.num_experts, top_k=c.top_k, expert_size=c.expert_size,
        pointer_heads=c.pointer_heads, pointer_dim=c.pointer_dim, pairs=c.pairs, router_gamma=gamma,
        optimizador="normuon-v5-100pct", lr_muon=opt.lr_muon, wd_muon=opt.wd_muon,
        ns_trunk=opt.ns_trunk, ns_experts=opt.ns_experts, strength=opt.strength,
        beta2=opt.beta2, adapt=opt.adapt, grad_stats=opt.grad_stats, refine=opt.refine, grupo_qk=opt.qk_group,
        dataset=DATA, revision=REV, gpu=gpu, torch=torch_ver,
        codigo={f: digest(Path(__file__).with_name(f)) for f in ("train.py", "modeling_cauce_moe.py", "optim.py")},
        **budget(net, opt, batch_size),
    )


def train(out, *, seed=101, batch_size=25, micro=25, stop=None, compile_attn=True, gamma=1e-3,
          model_cfg=None, opt_cfg=None, plan_only=False):
    _, steps, cuts = plan(batch_size)
    stop = steps if stop is None else stop
    if micro < 1 or batch_size % micro or not 1 <= stop <= steps:
        raise ValueError("Microlote o paso final inválido")
    model_cfg = dict(model_cfg or {})
    opt_cfg = dict(opt_cfg or {})

    if plan_only:
        with torch.device("meta"):
            net = CauceMoELM(CauceMoEConfig(**model_cfg))
            opt = NorMuonV5MoE(net, batch_size, seed=seed, **opt_cfg)
            cfg = make_cfg(net, opt, seed=seed, batch_size=batch_size, micro=micro, steps=steps,
                           compile_attn=compile_attn, gamma=gamma, gpu="meta",
                           torch_ver=str(torch.__version__), precision="bf16")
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
    net = CauceMoELM(CauceMoEConfig(**model_cfg)).cuda().train()
    ema = {k: v.clone() for k, v in net.state_dict().items()}
    opt = NorMuonV5MoE(net, batch_size, seed=seed, **opt_cfg)
    cfg = make_cfg(net, opt, seed=seed, batch_size=batch_size, micro=micro, steps=steps,
                   compile_attn=compile_attn, gamma=gamma, gpu=torch.cuda.get_device_name(),
                   torch_ver=str(torch.__version__), precision=precision)
    out.mkdir(exist_ok=True, parents=True)
    resume, log = out / "resume.pt", out / "log.jsonl"
    start, elapsed = 0, 0.0
    if (out / "resumen.json").exists():
        raise FileExistsError("La ejecución ya terminó")
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", mmap=True, weights_only=True)
        if saved["cfg"] != cfg:
            raise ValueError("Reanudación incompatible")
        net.load_state_dict(saved["model"])
        ema = {k: v.cuda() for k, v in saved["ema"].items()}
        opt.load_state_dict(saved["opt"])
        start, elapsed = saved["step"], saved["elapsed"]
        del saved
    if log.exists() and log.stat().st_size and json.loads(log.read_text().splitlines()[-1])["paso"] != start:
        raise ValueError("El registro no termina en el paso de reanudación")
    if start >= stop:
        raise ValueError("El paso final debe ser posterior al guardado")
    if compile_attn:
        for layer in net.layers:
            layer.attn_sublayer = torch.compile(layer.attn_sublayer, dynamic=False)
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
            grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            lr = opt.step(i, steps)
            # Congela el sesgo del enrutador en el último 10% para estabilizar la EMA final
            cur_gamma = gamma if step <= int(steps * 0.90) else 0.0
            load_stats = net.update_router_bias(cur_gamma)
            torch._foreach_lerp_(list(ema.values()), params, max(1.0 / step, .005))
            if step <= 3 or step % 25 == 0 or step in cuts or step == stop:
                torch.cuda.synchronize()
                elapsed = time.monotonic() - t0
                rec = dict(
                    paso=step, tokens=step * batch_size * T, perdida=loss.item(), grad=grad.item(),
                    lr=lr, segundos=elapsed, vram_gib=torch.cuda.max_memory_allocated() / 2**30,
                )
                if load_stats is not None:
                    rec["carga_min"] = round(load_stats[0], 3)
                    rec["carga_max"] = round(load_stats[1], 3)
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
        summary = dict(
            **cfg, segundos=elapsed, horas_gpu=elapsed / 3600, tokens_por_s=round(cfg["tokens"] / elapsed),
            vram_max_gib=max(json.loads(line)["vram_gib"] for line in log.read_text().splitlines()),
        )
        (out / "resumen.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--semilla", type=int, default=101)
    ap.add_argument("--lote", type=int, default=25)
    ap.add_argument("--micro", type=int, default=25)
    ap.add_argument("--hasta", type=int)
    ap.add_argument("--num-experts", type=int, default=16)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--expert-size", type=int, default=640)
    ap.add_argument("--shared-size", type=int, default=768)
    ap.add_argument("--kv-heads", type=int, default=4)
    ap.add_argument("--pointer-heads", type=int, default=4)
    ap.add_argument("--pointer-dim", type=int, default=32)
    ap.add_argument("--lr-muon", type=float, default=0.010)
    ap.add_argument("--wd-muon", type=float, default=0.02)
    ap.add_argument("--ns-trunk", type=int, default=5)
    ap.add_argument("--ns-experts", type=int, default=3)
    ap.add_argument("--strength", type=float, default=0.25)
    ap.add_argument("--beta2", type=float)
    ap.add_argument("--adapt", type=float, default=0.05)
    ap.add_argument("--router-gamma", type=float, default=1e-3)
    ap.add_argument("--sin-compilar", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--salida", type=Path)
    args = ap.parse_args()
    model_cfg = dict(
        num_experts=args.num_experts, top_k=args.top_k, expert_size=args.expert_size,
        shared_size=args.shared_size, num_key_value_heads=args.kv_heads,
        pointer_heads=args.pointer_heads, pointer_dim=args.pointer_dim,
    )
    opt_cfg = dict(
        lr_muon=args.lr_muon, wd_muon=args.wd_muon, ns_trunk=args.ns_trunk,
        ns_experts=args.ns_experts, strength=args.strength, beta2=args.beta2, adapt=args.adapt,
    )
    train(
        args.salida or ROOT / f"resultados/cauce-moe-v5/s{args.semilla}",
        seed=args.semilla, batch_size=args.lote, micro=args.micro, stop=args.hasta,
        compile_attn=not args.sin_compilar, gamma=args.router_gamma,
        model_cfg=model_cfg, opt_cfg=opt_cfg, plan_only=args.plan,
    )

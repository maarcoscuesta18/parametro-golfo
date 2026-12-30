"""Entrena Qwen Mini MoE con NorMuon V5 en Minigolfo (<= 3e17 FLOPs)."""

import argparse
import contextlib
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from huggingface_hub import hf_hub_download
from modeling_qwen_moe import QwenMiniConfig, QwenMiniLM, grouped_backend
from optim import NorMuonV5MoE, router_rate, wsd
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.parallel import DistributedDataParallel
from transformers import PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
DATA = "rubenfb23/parametro-golfo-train"
REV = "afaac338583a34e7437504a26f2bfb12f7424285"
T = 1000
SHARD_ROWS = 500_000
SPARSE_ROWS = 1_680_000
V2_ROWS = 864_000
V3_ROWS = 720_000
V4_ROWS = 680_000
SHARD = "data/train-00000-of-00004.parquet"
SHARD_SHA256 = "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766"

# La arquitectura se elige por separado de la receta y del optimizador de control.
SPARSE = {
    "hidden_size": 384,
    "num_hidden_layers": 10,
    "num_attention_heads": 6,
    "num_key_value_heads": 2,
    "num_experts": 32,
    "expert_size": 320,
    "ple_dim": 16,
    "buckets": 32768,
    "memory_dim": 16,
}

V2 = {
    **SPARSE,
    "hidden_size": 512,
    "num_hidden_layers": 12,
    "num_attention_heads": 8,
    "num_key_value_heads": 4,
    "num_experts": 16,
    "expert_size": 576,
    "packed_experts": True,
}

V3 = {
    **V2,
    "v3": True,
    "num_hidden_layers": 14,
    "num_key_value_heads": 2,
    "expert_size": 384,
    "ple_dim": 24,
    "buckets": 65536,
    "memory_dim": 24,
    "lex_dropout": 0.1,
}
V4 = {
    **V3,
    "v4": True,
    "v31": True,
    "num_hidden_layers": 16,
    "num_experts": 32,
    "expert_size": 256,
    "top_k": 3,
    "integral_router": True,
}
# Coeficientes proporcionales a cuota del examen / cuota del corpus (multiplicados por 7).
ROUTER_WEIGHTS = {"es": 4, "ca": 14, "gl": 14, "eu": 14}


def token_forms(tokenizer):
    """IDs equivalentes y sufijos de tres caracteres derivados del tokenizador oficial."""
    canonical, endings, pairs = {}, {}, []
    special = set(tokenizer.all_special_ids)
    for token in range(len(tokenizer)):
        raw = tokenizer.decode([token], clean_up_tokenization_spaces=False)
        text = unicodedata.normalize("NFKC", raw).strip().casefold()
        if not text or "\ufffd" in text or token in special:
            text = (token,)
        pairs.append((canonical.setdefault(text, token), endings.setdefault(text[-3:], token)))
    return torch.tensor(pairs, dtype=torch.long)


# La selección se mantiene explícita para poder reproducir el control con --recipe original.
TUNED = {
    "lr_experts": 0.0125,
    "warmup": 0.01,
    "taper": True,
    "gamma": 0.003,
    "aux": 0.003,
}


# Cambios respecto a TUNED. El piloto y la ejecución completa comparten estos valores.
SPARSE_TRIALS = {
    "inherited": {},
    "lower": {"lr_experts": 0.008},
    "higher": {"lr_experts": 0.016},
    "balance": {"gamma": 0.005, "aux": 0.01},
    "fast_balance": {"lr_experts": 0.016, "gamma": 0.005, "aux": 0.01},
    "fast_router": {"lr_experts": 0.016, "lr_router": 0.0005, "gamma": 0.005, "aux": 0.01},
    "memory": {"lr_ple": 0.0042, "lr_lexical": 0.010},
    "trunk": {"lr_muon": 0.008, "beta2": 0.98, "wd_muon": 0.01},
    "cooldown": {"cooldown": 0.35},
    "schedule": {"warmup": 0.02, "cooldown": 0.25},
    "balanced_decay": {"gamma": 0.005, "aux": 0.01, "cooldown": 0.35},
}


# Punto de partida de V2: la receta seleccionada en la A100 para la versión dispersa.
BALANCED = TUNED | SPARSE_TRIALS["balanced_decay"]
V2_TRIALS = {
    "balanced_decay": BALANCED,
    "lower": BALANCED | {"lr_experts": 0.010},
    "higher": BALANCED | {"lr_experts": 0.015},
    "router": BALANCED | {"aux": 0.005},
    "memory": BALANCED | {"lr_ple": 0.0042, "lr_lexical": 0.010},
    "trunk": BALANCED | {"lr_muon": 0.008},
    "cooldown": BALANCED | {"cooldown": 0.25},
    "ns2": BALANCED | {"ns_experts": 2},
}


def plan(batch=40, world=1, *, profile="base"):
    count = {
        "base": SHARD_ROWS,
        "sparse": SPARSE_ROWS,
        "v2": V2_ROWS,
        "v3": V3_ROWS,
        "v31": V3_ROWS,
        "v4": V4_ROWS,
        "v41": V4_ROWS,
    }[profile]
    if profile in ("v4", "v41") and not SHARD_ROWS <= count <= 750_000:
        raise ValueError("V4 requiere entre 500.000 y 750.000 lecturas")
    if batch < 1 or count % batch or world < 1 or batch % world:
        raise ValueError(f"--lote debe dividir {count} y ser múltiplo del número de GPU")
    steps = count // batch
    if steps % 20:
        raise ValueError("Se necesitan pasos múltiplos de 20 para los cinco cortes exactos")
    return batch, steps, {steps * p // 100: p for p in (10, 25, 50, 75, 100)}


def microbatch(batch, world, micro):
    local = batch // world
    if micro is None:
        return max(n for n in range(1, min(local, 20) + 1) if local % n == 0)
    if micro < 1 or local % micro:
        raise ValueError("--micro debe dividir el lote local")
    return micro


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def row_counts(count):
    """Lecturas acumuladas, incluidas las repeticiones en el mismo orden."""
    unique = min(count, SHARD_ROWS)
    return {"filas": count, "filas_distintas": unique, "filas_repetidas": count - unique}


def row_chunks(start, stop, *, with_lang=False):
    """Intervalo absoluto [start, stop). Cada pasada empieza en la primera fila del mismo fichero."""
    if not 0 <= start < stop <= SPARSE_ROWS:
        raise ValueError("Prefijo de entrenamiento fuera del plan")
    path = hf_hub_download(DATA, SHARD, repo_type="dataset", revision=REV)
    if digest(path) != SHARD_SHA256:
        raise ValueError(f"Parquet incorrecto: {SHARD}")
    with pq.ParquetFile(path) as file:
        if file.metadata.num_rows != SHARD_ROWS:
            raise ValueError(f"Número de filas incorrecto: {SHARD}")
        for epoch in range(start // SHARD_ROWS, (stop - 1) // SHARD_ROWS + 1):
            offset = epoch * SHARD_ROWS
            for group in range(file.num_row_groups):
                if offset >= stop:
                    break
                end = offset + file.metadata.row_group(group).num_rows
                if end > start:
                    first, last = max(start, offset), min(stop, end)
                    table = file.read_row_group(group, columns=["tokens", "lang"] if with_lang else ["tokens"])
                    col = table.column(0).slice(first - offset, last - first).combine_chunks()
                    if (
                        len(col) != last - first
                        or col.null_count
                        or not (col.value_lengths().to_numpy() == T + 1).all()
                    ):
                        raise ValueError("Bloques de entrenamiento incompletos")
                    chunk = torch.from_numpy(col.flatten().to_numpy().reshape(len(col), T + 1).astype("int32"))
                    if with_lang:
                        langs = table.column("lang").slice(first - offset, last - first).to_pylist()
                        weights = torch.tensor([ROUTER_WEIGHTS[k] for k in langs], dtype=chunk.dtype)
                        chunk = torch.cat((chunk, weights[:, None]), dim=1)
                    yield chunk
                offset = end


def rows(count):
    """Prefijo pequeño para los pilotos."""
    return torch.cat(list(row_chunks(0, count)))


def training_batches(start, stop, batch, *, with_lang=False):
    """Pasos en [start, stop). Un lote puede cruzar grupos o pasadas."""
    pending = None
    for chunk in row_chunks(start * batch, stop * batch, with_lang=with_lang):
        if pending is not None:
            chunk = torch.cat((pending, chunk))
        end = len(chunk) // batch * batch
        if end:
            yield from chunk[:end].split(batch)
        pending = chunk[end:] if end < len(chunk) else None
    if pending is not None:
        raise ValueError("Lote final incompleto")


def param_counts(model):
    c = model.config
    total = sum(p.numel() for p in model.parameters())
    inactive_experts = c.num_experts - c.top_k
    inactive = sum(inactive_experts * 3 * c.hidden_size * c.expert_size for _ in model.layers)
    return total, total - inactive


def budget(model, opt, batch=40, micro=None, *, profile="base"):
    c = model.config
    n_total, n_active = param_counts(model)
    _, steps, _ = plan(batch, opt.world, profile=profile)
    microbatch(batch, opt.world, micro)
    tokens = batch * T * steps
    ptr_total = c.pointer_heads * c.pointer_dim
    d, layers = c.hidden_size, c.num_hidden_layers
    router = d * c.num_experts * layers
    pointer = d * (3 * ptr_total + c.pointer_heads + 1)
    lookup = sum(table.weight.numel() for table in (model.tokens, model.ple, model.lexical))
    ns, scalar = opt.costs()
    adam = sum(p.numel() for group in opt.adam.param_groups for p in group["params"])
    # Cotas por canal, activación, puntuación de atención, experto y logit (ida y vuelta).
    allowance = layers * (384 * d + 48 * c.top_k * c.expert_size + 32 * c.num_attention_heads * T + 256 * c.num_experts)
    allowance += 48 * (c.vocab_size + c.pointer_heads * T) + 128 * d
    # Reserva para teselas causales de 128, incluida la diagonal completa.
    padded = ((T + 127) // 128) * 128
    extra = padded * (padded + 128) - T * (T + 1)
    parts = {
        "modelo": 6 * (n_active - lookup - router - pointer) * tokens,
        "router": 6 * router * tokens,
        "puntero": 6 * (pointer + T * ptr_total) * tokens,
        "atencion": 6 * (T + 1) * d * layers * tokens,
        "flash_recomputacion": (T + 1) * d * layers * tokens,
        "reserva_teselas": 7 * extra * d * layers * (tokens // T),
        "escalares_modelo": allowance * tokens,
        "normuon_ns": ns * steps,
        "normuon_escalares": scalar * steps,
        "adamw_clip": (32 * adam + 8 * n_total) * opt.world * steps,
        "ema": 3 * (n_total + layers * c.num_experts) * steps,
        "indices": (256 + 128 * layers * c.top_k) * tokens,
    }
    if c.v3:
        # Las proyecciones del experto compartido y los nuevos módulos ya están en n_active.
        # Reservas adicionales por canal y por pareja de posiciones (máscaras y mezcla de sufijos).
        parts["canon_puertas_saltos"] = layers * (128 * d + 48 * c.expert_size + 32 * c.num_experts) * tokens
        parts["sufijos"] = 128 * T * tokens
        parts["memoria_lexica"] = (512 + 128 * 6 * c.memory_dim) * tokens
    if c.v31:
        parts["confianza_copia"] = (256 * T + 4 * c.vocab_size + 1024) * tokens
        parts["residuo_v"] = 16 * (layers - 1) * c.num_key_value_heads * c.head_dim * tokens
    if c.v4:
        parts["control_router"] = 128 * layers * c.num_experts * steps * opt.world
    if c.v41:
        parts["router_adaptativo"] = (8 * d + 64 * layers * c.top_k) * tokens + (
            64 * layers * c.num_experts + 16 * d
        ) * steps * opt.world
    if c.v4:
        parts["bancos_y_mezcla"] = (128 * T + 128 * 8 * c.memory_dim + 4096) * tokens
    flops_6nd_activos = 6 * n_active * tokens
    flops_total = sum(parts.values())
    if max(flops_6nd_activos, flops_total) > 3 * 10**17:
        raise ValueError(
            f"Fuera del presupuesto de MiniGolfo: 6ND_act={flops_6nd_activos:.3e}, total={flops_total:.3e}"
        )
    return {
        "parametros": n_total,
        "activos": n_active,
        "tokens": tokens,
        "flops_6nd_activos": flops_6nd_activos,
        "flops": flops_total,
        "desglose": parts,
    }


def make_cfg(net, opt, *, seed, batch_size, micro, steps, cuts, compile_attn, gamma, profile="base"):
    c = net.config
    return dict(
        arquitectura=f"qwen-mini-moe-{profile}" if profile in ("v2", "v3", "v31", "v4", "v41") else "qwen-mini-moe",
        **({"control_router": "integral" if c.integral_router else "signo"} if c.v4 else {}),
        **(
            {
                "mezcla_expertos": "sigmoide_normalizada",
                "ganancia_router": [0.5, 1.5],
                "centro_ema": 0.02,
                "carga_ema": 0.05,
                "limite_experto": opt.expert_cap,
                "wsd_adamw": {key: list(v) for key, v in opt.schedules.items()},
            }
            if c.v41
            else {}
        ),
        **(
            {
                "expertos_compartidos": 1,
                "bancos_lexicos": 8 if c.v4 else 6,
                **({"copia_canonica": 2, "mezcla_conjunta": True, "dispatch": "auto"} if c.v4 else {}),
                "lex_dropout": c.lex_dropout,
                "pesos_router": ROUTER_WEIGHTS,
                "sufijos": [1, 2, 3, 4, 6] if c.v31 else [1, 2, 3],
                **({"muon_ple": opt.muon_ple, "nll": "sqrt_pesos_router_lote", "residuo_v": True} if c.v31 else {}),
                "canon_retardos": 2,
                "saltos": c.num_hidden_layers // 2,
            }
            if c.v3
            else {}
        ),
        etapa="minigolfo",
        semilla=seed,
        lote=batch_size,
        micro=micro,
        contexto=T,
        pasos=steps,
        compilar=compile_attn,
        gpus=opt.world,
        torch=str(torch.__version__),
        checkpoints={f"ck_{p:03d}": step for step, p in cuts.items()},
        capas=c.num_hidden_layers,
        ancho=c.hidden_size,
        cabezas=c.num_attention_heads,
        kv_cabezas=c.num_key_value_heads,
        ple_dim=c.ple_dim,
        buckets=c.buckets,
        memory_dim=c.memory_dim,
        rope_theta=c.rope_theta,
        num_experts=c.num_experts,
        top_k=c.top_k,
        expert_size=c.expert_size,
        pointer_heads=c.pointer_heads,
        pointer_dim=c.pointer_dim,
        aux_loss_coef=c.aux_loss_coef,
        router_gamma=gamma,
        optimizador="adamw" if opt.adam_only else "normuon-v6-adamw" if opt.v6 else "normuon-v5-adamw",
        wsd={
            "warmup": opt.warmup,
            "estable": 1 - opt.warmup - opt.cooldown,
            "cooldown": opt.cooldown,
            "caida": "1-sqrt",
            "final": 0.03,
        },
        router_taper=opt.taper,
        clip=1.0,
        ema_min=0.005,
        adamw=[
            {
                "lr": g["peak"],
                "wd": g["weight_decay"],
                "betas": list(g["betas"]),
                **({"schedule": g["schedule"]} if c.v41 else {}),
            }
            for g in opt.adam.param_groups
        ],
        lr_muon=opt.lr_muon,
        lr_router=opt.lr_router,
        lr_experts=opt.lr_experts,
        lr_ple=opt.lr_ple,
        lr_lexical=opt.lr_lexical,
        wd_muon=opt.wd_muon,
        ns_trunk=opt.ns_trunk,
        ns_experts=opt.ns_experts,
        strength=opt.strength,
        beta2=opt.beta2,
        adapt=opt.adapt,
        grad_stats=opt.grad_stats,
        refine=opt.refine,
        grupo_qk=opt.qk_group,
        max_ratio=opt.max_ratio,
        dataset=DATA,
        revision_datos=REV,
        **row_counts(steps * batch_size),
        filas_por_corte={f"ck_{p:03d}": row_counts(step * batch_size) for step, p in cuts.items()},
        parquet=SHARD,
        sha256_parquet=[SHARD_SHA256],
        codigo={f: digest(Path(__file__).with_name(f)) for f in ("train.py", "modeling_qwen_moe.py", "optim.py")},
        **budget(net, opt, batch_size, micro, profile=profile),
    )


def trim_log(path, step):
    """Descarta solo la cola no consolidada. Un paso sin salto de línea no está completo."""
    if not path.exists():
        return
    with path.open("rb+") as f:
        while line := f.readline():
            pos = f.tell() - len(line)
            try:
                complete = line.endswith(b"\n") and json.loads(line)["paso"] <= step
            except (ValueError, KeyError, TypeError):
                if f.peek(1):
                    raise
                complete = False
            if not complete:
                f.truncate(pos)
                break


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def prepare_output(out, cfg, start):
    out.mkdir(exist_ok=True, parents=True)
    recipe = out / "receta.json"
    if recipe.exists() and json.loads(recipe.read_text(encoding="utf-8")) != cfg:
        raise ValueError("La carpeta contiene otra receta. Usa otra salida o recupera el código original.")
    for pattern in ("ck_[0-9][0-9][0-9].tmp", "prueba_[0-9]*.tmp"):
        for path in out.glob(pattern):
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
    (out / "resume.tmp").unlink(missing_ok=True)
    trim_log(out / "log.jsonl", start)
    write_json(recipe, cfg)


def save_resume(out, state, tmp_dir=None):
    tmp = out / "resume.tmp"
    if tmp_dir is None:
        torch.save(state, tmp)
    else:
        tmp_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp_dir) as stage:
            local = Path(stage) / "resume.pt"
            torch.save(state, local)
            shutil.copyfile(local, tmp)
    # La sustitución final siempre ocurre en el mismo sistema de archivos.
    tmp.replace(out / "resume.pt")


def export(out, name, net, tok, ema):
    tmp = out / (name + ".tmp")
    net.save_pretrained(tmp, state_dict=ema)
    tok.save_pretrained(tmp)
    tmp.rename(out / name)
    print("checkpoint", name, flush=True)


def backward_step(forward, batch, micro, rank, world, device, bf16, aux_coef, *, with_lang=False):
    # La media debe ser idéntica en todas las réplicas y microlotes.
    weight_mean = batch[:, -1].float().sqrt().mean().to(device) if with_lang else None
    chunks = batch[rank::world].split(micro)
    losses = torch.zeros(2, device=device)
    for j, chunk in enumerate(chunks):
        xy = chunk.to(device, dtype=torch.long, non_blocking=True)
        kwargs = {}
        if with_lang:
            kwargs["weight_mean"] = weight_mean
            kwargs["row_weights"] = xy[:, -1].float()
            xy = xy[:, :-1]
        defer = world > 1 and j + 1 < len(chunks)
        with forward.no_sync() if defer else contextlib.nullcontext():
            with torch.autocast(device.type, torch.bfloat16, enabled=bf16):
                result = forward(xy[:, :-1], targets=xy[:, 1:], return_aux=aux_coef > 0, **kwargs)
                nll, aux = result if aux_coef else (result, result.new_zeros(()))
            scale = len(chunk) / len(batch)
            total = nll + aux_coef * aux
            (total * scale * world).backward()
        losses.add_(torch.stack((nll.detach(), aux.detach())), alpha=scale)
    return losses


def sync_router(net, world, gamma, log):
    if world > 1:
        if net.config.v41:
            dist.all_reduce(net.layers[0].moe._input_sum)
        for layer in net.layers:
            dist.all_reduce(layer.moe._load_counts)
            if net.config.v3:
                dist.all_reduce(layer.moe._weighted_counts)
    return net.update_router_bias(gamma, log=log)


def train(
    out,
    *,
    seed=101,
    batch_size=40,
    micro=None,
    stop=None,
    compile_attn=True,
    gamma=0.001,
    profile="base",
    model_cfg=None,
    opt_cfg=None,
    plan_only=False,
    resume_every=1250,
    tmp_dir=None,
):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    _, steps, cuts = plan(batch_size, world, profile=profile)
    micro = microbatch(batch_size, world, micro)
    stop = steps if stop is None else stop
    if not 1 <= stop <= steps or resume_every < 1 or not 0 <= gamma < math.inf:
        raise ValueError("--hasta, --resume-every o --router-gamma inválido")
    config = QwenMiniConfig(**(model_cfg or {}))
    options = dict(batch=batch_size, seed=seed, world=world, **(opt_cfg or {}))
    with torch.device("meta"):
        model = QwenMiniLM(config)
        optimizer = NorMuonV5MoE(model, **options)
        cfg = make_cfg(
            model,
            optimizer,
            seed=seed,
            batch_size=batch_size,
            micro=micro,
            steps=steps,
            cuts=cuts,
            compile_attn=compile_attn,
            gamma=gamma,
            profile=profile,
        )
    if plan_only:
        cfg.update(salida=str(out), hasta=stop, resume_every=resume_every)
        if int(os.environ.get("RANK", "0")) == 0:
            print(json.dumps(cfg, indent=2), flush=True)
        return cfg

    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl")
    try:
        # El coste causal presupone SDPA fusionada. Fallar si solo hay atención densa.
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            run_training(out, config, options, cfg, cuts, stop, local, resume_every, tmp_dir)
    finally:
        if world > 1:
            dist.destroy_process_group()


def run_training(out, config, options, cfg, cuts, stop, local, resume_every, tmp_dir):
    world, steps, batch_size = cfg["gpus"], cfg["pasos"], cfg["lote"]
    rank = dist.get_rank() if world > 1 else 0
    device = torch.device("cuda", local)
    main_rank = rank == 0
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    if config.v4:
        mm = grouped_backend(device, config.hidden_size, config.expert_size) if bf16 else None
        cfg["dispatch"] = "grouped_mm" if mm is not None else "packed"
        if main_rank:
            print(f"V4 dispatch: {cfg['dispatch']}", flush=True)
    cfg.update(gpu=torch.cuda.get_device_name(), precision="bf16" if bf16 else "fp32", sdpa=["flash", "efficient"])
    if digest(TOKENIZER) != "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55":
        raise ValueError("Tokenizador incorrecto")
    torch.manual_seed(cfg["semilla"])
    torch.set_float32_matmul_precision("highest")
    net = QwenMiniLM(config).to(device).train()
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(TOKENIZER), bos_token="<bos>", eos_token="<eos>", clean_up_tokenization_spaces=False
    )
    if config.v3:
        net.forms.copy_(token_forms(tok))
    opt = NorMuonV5MoE(net, **options)
    resume, log = out / "resume.pt", out / "log.jsonl"
    start, elapsed, pending, ema = 0, 0.0, None, None
    if (out / "resumen.json").exists():
        raise FileExistsError("La ejecución ya terminó")
    if not resume.exists() and any(out.glob("ck_[0-9][0-9][0-9]")):
        raise ValueError("Hay checkpoints pero falta resume.pt. Recupera el estado o usa otra salida.")
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved["cfg"] != cfg:
            raise ValueError("Reanudación incompatible. Revisa la receta y la revisión del código.")
        net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        start, elapsed, pending = saved["step"], saved["elapsed"], saved["export"]
        if main_rank:
            ema = {k: v.to(device) for k, v in saved["ema"].items()}
        del saved
    if start > stop:
        raise ValueError("--hasta es anterior al paso guardado")
    if cfg["compilar"]:
        for layer in net.layers:
            layer.attn_sublayer = torch.compile(layer.attn_sublayer, dynamic=False)
    # Los contadores son locales hasta el final de la acumulación; DDP no debe pisarlos.
    forward = DistributedDataParallel(net, device_ids=[local], broadcast_buffers=False) if world > 1 else net
    if main_rank:
        prepare_output(out, cfg, start)
        # Los mapas de formas son enteros constantes. Se exportan intactos junto a la EMA.
        state = net.state_dict()
        floating = [k for k, v in state.items() if v.is_floating_point()]
        params = [state[k] for k in floating]
        if ema is None:
            ema = {k: v.clone() for k, v in net.state_dict().items()}
        averages = [ema[k] for k in floating]
        if pending and not (out / pending).exists():
            export(out, pending, net, tok, ema)
        print(json.dumps(cfg), flush=True)
    if world > 1:
        dist.barrier()
    data = training_batches(start, stop, batch_size, with_lang=config.v3)
    t0 = time.monotonic() - elapsed
    window = torch.zeros((), device=device)
    window_start = start
    with log.open("a", buffering=1, encoding="utf-8") if main_rank else contextlib.nullcontext() as stream:
        for i in range(start, stop):
            step = i + 1
            save = step % resume_every == 0 or step in cuts or step == stop
            logging = step <= 3 or step % 25 == 0 or save
            if config.lex_dropout:
                # Mismo descarte al reanudar un paso con la misma topología.
                torch.cuda.manual_seed((cfg["semilla"] + i * world + rank) % 2**64)
            net.zero_grad(set_to_none=True)
            losses = backward_step(
                forward,
                next(data),
                cfg["micro"],
                rank,
                world,
                device,
                bf16,
                cfg["aux_loss_coef"],
                with_lang=config.v3,
            )
            grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            lr = opt.step(i, steps)
            gamma = router_rate(step, steps, cfg["router_gamma"], opt.taper, opt.cooldown)
            stats = sync_router(net, world, gamma, logging and main_rank)
            window.add_(losses[0])
            if main_rank:
                torch._foreach_lerp_(averages, params, max(1.0 / step, 0.005))
            if logging:
                peak = torch.tensor(torch.cuda.max_memory_allocated(), device=device)
                if world > 1:
                    dist.all_reduce(losses)
                    dist.all_reduce(window)
                    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
                if main_rank:
                    torch.cuda.synchronize()
                    elapsed = time.monotonic() - t0
                    nll, aux = losses.tolist()
                    rec = dict(
                        paso=step,
                        tokens=step * batch_size * T,
                        **row_counts(step * batch_size),
                        perdida=nll,
                        perdida_media=window.item() / (step - window_start),
                        pasos_media=step - window_start,
                        perdida_aux=aux,
                        grad=grad.item(),
                        lr=lr,
                        lr_experts=lr if opt.adam_only else opt.lr_experts * wsd(i, steps, opt.warmup, opt.cooldown),
                        router_gamma=gamma,
                        segundos=elapsed,
                        vram_gib=peak.item() / 2**30,
                        **stats,
                    )
                    print(json.dumps(rec, allow_nan=False), file=stream)
                    del rec["asignaciones_por_capa"]
                    print(json.dumps(rec, allow_nan=False), flush=True)
                window.zero_()
                window_start = step
            if save:
                if main_rank:
                    name = f"ck_{cuts[step]:03d}" if step in cuts else None
                    if step == stop and name is None:
                        name = f"prueba_{step}"
                    # Primero consolidar el paso. Si se corta la exportación, se reconstruye al volver.
                    save_resume(
                        out,
                        {
                            "cfg": cfg,
                            "step": step,
                            "elapsed": elapsed,
                            "model": net.state_dict(),
                            "ema": ema,
                            "opt": opt.state_dict(),
                            "export": name,
                        },
                        tmp_dir,
                    )
                    if name:
                        export(out, name, net, tok, ema)
                if world > 1:
                    dist.barrier()
    if main_rank and stop == steps:
        peak = max(json.loads(line)["vram_gib"] for line in log.read_text(encoding="utf-8").splitlines())
        summary = dict(
            **cfg,
            segundos=elapsed,
            horas_gpu=elapsed * world / 3600,
            tokens_por_s=round(cfg["tokens"] / elapsed),
            vram_max_gib=peak,
            vram_max_gb=peak * 2**30 / 1e9,
        )
        write_json(out / "resumen.json", summary)
        print(json.dumps(summary), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", choices=("original", "tuned", *sorted(SPARSE_TRIALS.keys() | V2_TRIALS.keys())))
    profiles = ap.add_mutually_exclusive_group()
    profiles.add_argument(
        "--sparse",
        dest="profile",
        action="store_const",
        const="sparse",
        help="10 capas de ancho 384, dos expertos de 32 y 1.680 M tokens",
    )
    profiles.add_argument(
        "--v2",
        dest="profile",
        action="store_const",
        const="v2",
        help="12 capas de ancho 512, dos expertos de 16 y 864 M tokens",
    )
    profiles.add_argument(
        "--v3",
        dest="profile",
        action="store_const",
        const="v3",
        help="14 capas, dos expertos de 16 más uno compartido y 720 M tokens",
    )
    profiles.add_argument(
        "--v31",
        dest="profile",
        action="store_const",
        const="v31",
        help="V3.1 con copia adaptativa, residuos V y NLL ponderada",
    )
    profiles.add_argument(
        "--v4", dest="profile", action="store_const", const="v4", help="16 capas, MoE 32 top-3 y 680 M de tokens"
    )
    profiles.add_argument(
        "--v41", dest="profile", action="store_const", const="v41", help="V4.1 con router adaptativo y NorMuon V6"
    )
    ap.add_argument("--router-sign", action="store_true", help="Control V4 con el sesgo de V3.1")
    ap.add_argument("--muon-ple", action="store_true", help="NorMuon por capa en la tabla PLE de V3.1 o V4")
    ap.set_defaults(profile="base")
    ap.add_argument("--semilla", type=int, default=101)
    ap.add_argument("--lote", type=int, default=40)
    ap.add_argument("--micro", type=int)
    ap.add_argument("--hasta", type=int)
    ap.add_argument("--num-experts", type=int)
    ap.add_argument("--top-k", type=int)
    ap.add_argument("--expert-size", type=int)
    ap.add_argument("--adam-only", action="store_true")
    ap.add_argument("--kv-heads", dest="num_key_value_heads", type=int)
    ap.add_argument("--pointer-heads", type=int, default=4)
    ap.add_argument("--pointer-dim", type=int, default=32)
    ap.add_argument("--lr-muon", type=float)
    ap.add_argument("--lr-router", type=float)
    ap.add_argument("--lr-experts", type=float)
    ap.add_argument("--lr-ple", type=float)
    ap.add_argument("--lr-lexical", type=float)
    ap.add_argument("--warmup", type=float)
    ap.add_argument("--cooldown", type=float)
    ap.add_argument("--router-taper", dest="taper", action=argparse.BooleanOptionalAction)
    ap.add_argument("--wd-muon", type=float)
    ap.add_argument("--ns-trunk", type=int, default=5)
    ap.add_argument("--ns-experts", type=int)
    ap.add_argument("--strength", type=float, default=0.25)
    ap.add_argument("--beta2", type=float)
    ap.add_argument("--adapt", type=float, default=0.05)
    ap.add_argument("--router-gamma", type=float)
    ap.add_argument("--aux-loss", dest="aux", type=float)
    ap.add_argument("--sin-compilar", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--salida", type=Path)
    ap.add_argument("--refine", type=int, choices=(0, 1), default=0)
    ap.add_argument("--max-ratio", type=float, default=0.0)
    ap.add_argument("--resume-every", type=int, default=1250)
    ap.add_argument("--tmp-dir", type=Path)
    args = ap.parse_args(argv)
    if args.router_sign and args.profile != "v4":
        raise ValueError("--router-sign requiere --v4")
    args.recipe = args.recipe or ("balanced_decay" if args.profile in ("v2", "v3", "v31", "v4", "v41") else "tuned")
    if args.profile in ("v3", "v31", "v4", "v41"):
        if args.recipe != "balanced_decay":
            raise ValueError("V3 parte de balanced_decay")
        overrides = BALANCED | {"aux": 0.005}
    elif args.profile == "v2":
        if args.recipe not in V2_TRIALS:
            raise ValueError("Receta incompatible con --v2")
        overrides = V2_TRIALS[args.recipe].copy()
    elif args.recipe in ("original", "tuned"):
        overrides = {} if args.recipe == "original" else TUNED.copy()
    elif args.profile == "sparse" and args.recipe in SPARSE_TRIALS:
        overrides = TUNED | SPARSE_TRIALS[args.recipe]
    else:
        raise ValueError("Receta incompatible con el perfil seleccionado")
    gamma = overrides.pop("gamma", 0.001)
    for key in (
        "lr_muon",
        "lr_experts",
        "lr_router",
        "lr_ple",
        "lr_lexical",
        "wd_muon",
        "warmup",
        "cooldown",
        "taper",
        "beta2",
        "ns_experts",
        "aux",
    ):
        value = getattr(args, key)
        if value is not None:
            overrides[key] = value
    model_cfg = {
        **{
            "base": {},
            "sparse": SPARSE,
            "v2": V2,
            "v3": V3,
            "v31": V3 | {"v31": True},
            "v4": V4,
            "v41": V4 | {"v41": True},
        }[args.profile],
        "pointer_heads": args.pointer_heads,
        "pointer_dim": args.pointer_dim,
        "aux_loss_coef": overrides.pop("aux", 0.01),
    }
    if args.router_sign:
        model_cfg["integral_router"] = False
    for key in ("num_experts", "expert_size", "num_key_value_heads", "top_k"):
        if getattr(args, key) is not None:
            model_cfg[key] = getattr(args, key)
    opt_cfg = {
        "adam_only": args.adam_only,
        "ns_trunk": args.ns_trunk,
        "strength": args.strength,
        **overrides,
        "adapt": args.adapt,
        "refine": bool(args.refine),
        "max_ratio": args.max_ratio,
    }
    if args.muon_ple:
        if args.profile not in ("v31", "v4") or args.adam_only:
            raise ValueError("--muon-ple requiere --v31 o --v4 sin --adam-only")
        opt_cfg["muon_ple"] = True
    variant = "adamw" if args.adam_only else "v6" if args.profile == "v41" else "v5"
    if args.profile != "base":
        variant += "-" + args.profile + ("-muon-ple" if args.muon_ple else "")
    if args.router_sign:
        variant += "-sign"
    return train(
        args.salida or ROOT / f"resultados/qwen-mini-{variant}-{args.recipe}/s{args.semilla}",
        seed=args.semilla,
        profile=args.profile,
        batch_size=args.lote,
        micro=args.micro,
        stop=args.hasta,
        compile_attn=not args.sin_compilar,
        gamma=gamma if args.router_gamma is None else args.router_gamma,
        model_cfg=model_cfg,
        opt_cfg=opt_cfg,
        plan_only=args.plan,
        resume_every=args.resume_every,
        tmp_dir=args.tmp_dir,
    )


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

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
from modeling_qwen_moe import CE_CHUNK, QwenMiniConfig, QwenMiniLM, grouped_backend
from optim import NorMuonV5MoE, router_rate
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
V5_ROWS = 750_000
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
V5 = {
    **V4,
    "v5": True,
    "num_hidden_layers": 18,
    "num_attention_heads": 6,
    "num_experts": 48,
    "expert_size": 224,
    "shared_size": 352,
    "buckets": 262144,
    "memory_dim": 48,
    "ple_dim": 32,
}
V51 = {
    **V5,
    "v51": True,
    "depth_readout": True,
    "swa_window": 256,
    "relu2_experts": True,
    "rosa": True,
    "value_embeds": True,
    "x0_residual": True,
    "num_attention_heads": 8,
    "num_experts": 80,
    "top_k": 5,
    "expert_size": 208,
    "shared_size": 256,
    "buckets": 262144,
}
V52 = {
    **V51,
    "v52": True,
    "swa_window": 128,
    "num_experts": 128,
    "expert_size": 192,
    "prefix_bits": 23,
    "blend_075": 0.20,
}

V53 = {
    **V52,
    "v53": True,
    "calibrated_prefix": True,
    "dual_residual": False,
    "boundary_prior": True,
    "fast_ema": True,
}

V54 = {
    **V53,
    "v54": True,
    "num_experts": 144,
    "expert_size": 176,
    "dual_residual": True,
}

# Coeficientes proporcionales a cuota del examen / cuota del corpus (multiplicados por 7).
ROUTER_WEIGHTS = {"es": 4, "ca": 14, "gl": 14, "eu": 14}
LANG_IDS = {lang: i for i, lang in enumerate(ROUTER_WEIGHTS)}
LANG_BASE = (1.0, math.sqrt(14 / 4), math.sqrt(14 / 4), math.sqrt(14 / 4))
# Pesos relativos alineados con BPB por idioma (amortiguados al ~84 % para contener sobreajuste en repetición).
LANG_TARGET = (1.0, 3.40, 2.90, 3.40)
PILOT_ROWS = 60_000
PILOT_VALIDATION_ROWS = 2_000


def v51_lang_weights(i, steps, *, ramp=True):
    """Interpola desde sqrt(4/14) hasta pesos alineados con bytes/token en la segunda mitad."""
    if not ramp:
        return LANG_BASE
    progress = (i + 1) / steps
    alpha = min(1.0, max(0.0, (progress - 0.50) / 0.40))
    return tuple(base + alpha * (target - base) for base, target in zip(LANG_BASE, LANG_TARGET, strict=True))


def boundary_rules(tokenizer_path):
    """Máscara de pares incompatibles con ByteLevel y BPE, 8 destinos por byte."""
    import numpy as np

    spec = json.loads(tokenizer_path.read_bytes())
    model = spec["model"]
    if spec["pre_tokenizer"]["type"] != "ByteLevel" or not spec["pre_tokenizer"]["use_regex"]:
        raise ValueError("Se necesita el pretokenizador ByteLevel oficial")
    vocab = model["vocab"]
    # Inversa de la codificación de bytes usada por ByteLevel.
    plain = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    remap = {chr(i): i for i in plain}
    remap.update({chr(256 + j): i for j, i in enumerate(sorted(set(range(256)) - plain))})
    tokens = [None] * len(vocab)
    for symbol, idx in vocab.items():
        tokens[idx] = bytes(remap[c] for c in symbol)
    # No extender la regla a fronteras dudosas (contracciones, dígitos, puntuación).
    left_ok, right_ok, complete, continuation, lead = [set() for _ in range(5)]
    for idx, raw in enumerate(tokens):
        if idx < 2:
            continue
        if 128 <= raw[0] < 192:
            continuation.add(idx)
        if 194 <= raw[-1] <= 244:
            lead.add(idx)
        try:
            word = raw.decode("utf8")
        except UnicodeDecodeError:
            continue
        complete.add(idx)
        if word.isalpha():
            right_ok.add(idx)
        # Una contracción inglesa aislada por el regex termina como máximo
        # en dos letras. Un prefijo con espacio también asegura continuidad.
        if (word.startswith(" ") and word[1:].isalpha()) or (len(word) >= 3 and word.isalpha()):
            left_ok.add(idx)

    forbidden = np.zeros((len(vocab), len(vocab)), dtype=np.bool_)
    forbidden[np.ix_(list(complete), list(continuation))] = True
    forbidden[np.ix_(list(lead), list(set(range(2, len(vocab))) - continuation))] = True
    merges = [(vocab[a], vocab[b], vocab[a+b]) for a, b in model["merges"]]
    # Al recorrer BPE al revés, cada lista contiene las piezas finales que
    # todavía tendrían ese extremo expuesto al llegar al rango de la fusión.
    endings = [[i] if i in left_ok else [] for i in range(len(vocab))]
    beginnings = [[i] if i in right_ok else [] for i in range(len(vocab))]
    for a, b, parent in reversed(merges):
        if endings[a] and beginnings[b]:
            forbidden[np.ix_(endings[a], beginnings[b])] = True
        endings[b].extend(endings[parent])
        beginnings[a].extend(beginnings[parent])
    return torch.from_numpy(np.packbits(forbidden, axis=-1, bitorder="little"))


def token_forms(tokenizer, *, extended=False):
    """IDs equivalentes y sufijos (y raíz/forma sin tildes en V5.1) derivados del tokenizador oficial."""
    canonical, endings, stems, folded_map, rows_out = {}, {}, {}, {}, []
    special = set(tokenizer.all_special_ids)
    for token in range(len(tokenizer)):
        raw = tokenizer.decode([token], clean_up_tokenization_spaces=False)
        text = unicodedata.normalize("NFKC", raw).strip().casefold()
        if not text or "\ufffd" in text or token in special:
            text = (token,)
            fold = (token,)
            stem_key = (token,)
        else:
            fold = "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))
            fold = fold or text
            stem_key = fold[:3]
        pair = (canonical.setdefault(text, token), endings.setdefault(text[-3:], token))
        if extended:
            pair += (stems.setdefault(stem_key, token), folded_map.setdefault(fold, token))
        rows_out.append(pair)
    return torch.tensor(rows_out, dtype=torch.long)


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
    "fast_router": {
        "lr_experts": 0.016,
        "lr_router": 0.0005,
        "gamma": 0.005,
        "aux": 0.01,
    },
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
        "v5": V5_ROWS,
        "v51": V5_ROWS,
        "v51_pilot": PILOT_ROWS,
    }[profile]
    if profile in ("v4", "v41") and not SHARD_ROWS <= count <= 750_000:
        raise ValueError("V4 requiere entre 500.000 y 750.000 lecturas")
    if batch < 1 or count % batch or world < 1 or batch % world:
        raise ValueError(f"--lote debe dividir {count} y ser múltiplo del número de GPU")
    steps = count // batch
    if profile == "v51_pilot":
        return batch, steps, {}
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
    return {
        "filas": count,
        "filas_distintas": unique,
        "filas_repetidas": count - unique,
    }


def row_chunks(start, stop, *, with_lang=False, lang_ids=False):
    """Intervalo absoluto [start, stop). Cada pasada empieza en la primera fila del mismo fichero."""
    if lang_ids and not with_lang:
        raise ValueError("Se necesitan idiomas para el diagnóstico")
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
                        if lang_ids:
                            ids = torch.tensor([LANG_IDS[k] for k in langs], dtype=chunk.dtype)
                            chunk = torch.cat((chunk, ids[:, None]), dim=1)
                        chunk = torch.cat((chunk, weights[:, None]), dim=1)
                    yield chunk
                offset = end


def rows(count):
    """Prefijo pequeño para los pilotos."""
    return torch.cat(list(row_chunks(0, count)))


def training_batches(start, stop, batch, *, with_lang=False, lang_ids=False):
    """Pasos en [start, stop). Un lote puede cruzar grupos o pasadas."""
    pending = None
    for chunk in row_chunks(start * batch, stop * batch, with_lang=with_lang, lang_ids=lang_ids):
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
    ffn_mats = 2 if c.relu2_experts else 3
    inactive = sum(inactive_experts * ffn_mats * c.hidden_size * c.expert_size for _ in model.layers)
    if c.v5:
        # V5.1 consulta dos filas de ancho mitad por banco, más tablas VE y ROSA por índice.
        tables = [
            (model.tokens, 1),
            (model.ple, 1),
            (model.lexical, 16 if c.v51 else 8),
        ]
        if c.value_embeds:
            tables.append((model.value_embeds, 1))
        if c.rosa:
            tables.extend(((model.rosa_embed, 1), (model.rosa_len, 1), (model.rosa_dist, 1)))
        inactive += sum((table.num_embeddings - rows) * table.embedding_dim for table, rows in tables)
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
    tables = [model.tokens, model.ple, model.lexical]
    if c.value_embeds:
        tables.append(model.value_embeds)
    if c.rosa:
        tables.extend((model.rosa_embed, model.rosa_len, model.rosa_dist))
    lookup = sum(table.weight.numel() for table in tables)
    attention_width = c.num_attention_heads * c.head_dim
    active_lookup = (
        d
        + layers * c.ple_dim
        + 8 * c.memory_dim
        + (model.n_ve * c.num_key_value_heads * c.head_dim if c.value_embeds else 0)
        + (3 * 128 if c.rosa else 0)
        if c.v5
        else lookup
    )
    ns, scalar = opt.costs()
    adam = sum(p.numel() for group in opt.adam.param_groups for p in group["params"])
    # Cotas por canal, activación, puntuación de atención, experto y logit (ida y vuelta).
    ffn_allow = 32 if c.relu2_experts else 48
    allowance = layers * (
        384 * d + ffn_allow * c.top_k * c.expert_size + 32 * c.num_attention_heads * T + 256 * c.num_experts
    )
    allowance += 48 * (c.vocab_size + c.pointer_heads * T) + 128 * d
    # Atención causal global o híbrida SWA + teselas de 128 (incluida la diagonal completa).
    n_global = sum(1 for i in range(layers) if not c.swa_window or (i + 1) % 3 == 0 or i == layers - 1)
    n_local = layers - n_global
    global_pairs = T * (T + 1) // 2
    local_pairs = (
        c.swa_window * T - c.swa_window * (c.swa_window - 1) // 2
        if c.swa_window and c.swa_window < T
        else global_pairs
    )
    total_pairs = n_global * global_pairs + n_local * local_pairs
    n_tiles = (T + 127) // 128
    global_tile_pairs = (n_tiles * (n_tiles + 1) // 2) * 128 * 128
    if c.swa_window and c.swa_window < T:
        w_tiles = (c.swa_window + 127) // 128 + 1
        local_tile_pairs = sum(min(r + 1, w_tiles) for r in range(n_tiles)) * 128 * 128
    else:
        local_tile_pairs = global_tile_pairs
    extra_pairs = n_global * (global_tile_pairs - global_pairs) + n_local * (local_tile_pairs - local_pairs)
    # Flex separa dQ y dK/dV. Cada rama recalcula QK y ambas calculan dP,
    # lo que añade dos QK y un dP a las seis multiplicaciones habituales.
    recompute = 3 if c.v5 else 1
    parts = {
        "modelo": 6 * (n_active - active_lookup - router - pointer) * tokens,
        "router": 6 * router * tokens,
        "puntero": 6 * (pointer + T * ptr_total) * tokens,
        "atencion": 12 * total_pairs * attention_width * (tokens // T),
        "flex_recomputacion" if c.v5 else "flash_recomputacion": 2
        * recompute
        * total_pairs
        * attention_width
        * (tokens // T),
        "reserva_teselas": 2 * (6 + recompute) * extra_pairs * attention_width * (tokens // T),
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
        parts["canon_puertas_saltos"] = layers * (128 * d + ffn_allow * c.expert_size + 32 * c.num_experts) * tokens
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
    diagnostics = {}
    if c.v5:
        dense = sum(p.numel() for group in opt.mix.param_groups for p in group["params"])
        parts["ademamix"] = 48 * dense * steps * opt.world
        parts["canon_xsa_dropout"] = (160 * d + ffn_allow * c.shared_size + 64 * attention_width) * layers * tokens
        parts["recencia_mascara_z"] = (96 * T + 16 * c.vocab_size + 32 * active_lookup) * tokens
        parts["sufijos_puntero"] = (16 + 16 * c.pointer_heads) * T * tokens
        parts["ema_control"] = 3 * layers * c.num_experts * steps
        diagnostics = {
            "parametros_tablas": lookup,
            "tablas_por_token": active_lookup,
            "activos_sin_tablas": n_active - active_lookup,
            "flops_6nd_con_tokens": 6 * (n_active - active_lookup + model.tokens.weight.numel()) * tokens,
            "flops_6nd_con_tablas_completas": 6 * (n_active - active_lookup + lookup) * tokens,
        }
    if c.v51:
        parts["indices_dobles"] = 1024 * tokens
        parts["mezcla_rutas_fp32"] = 16 * d * layers * c.top_k * tokens
        parts["recomputacion_ce"] = 32 * c.vocab_size * tokens
        if c.depth_readout:
            parts["lectura_profundidad"] = (192 * d + 128) * tokens
        if c.rosa:
            parts["rosa"] = (32 * T + 64 * 128) * tokens
        if c.value_embeds:
            parts["value_embeds"] = 32 * layers * c.num_key_value_heads * c.head_dim * tokens
        if c.x0_residual:
            parts["x0_residual"] = 16 * layers * d * tokens
    if c.prefix_bits:
        # Reserva por token para índices, ordenación, votos, MLP (hasta cuatro
        # candidatos por token) y scatter de logits. Pesos ya incluidos en 6ND.
        parts["memoria_prefijos"] = (32768 + 8 * c.vocab_size) * tokens * opt.world
        diagnostics["bytes_memoria_prefijos"] = model.prefix.slots.numel() * 8
    if c.calibrated_prefix:
        # Orden adicional, consenso, margen, mezcla y hasta cuatro aciertos anteriores.
        parts["calibracion_prefijos"] = (65536 + 4 * c.vocab_size) * tokens * opt.world
        if c.v54:
            # Dos órdenes más, claves dobles, ordenación, consenso y calibración.
            parts["prefijos_largos"] = 131072 * tokens * opt.world
    if c.dual_residual:
        parts["rotacion_residual"] = (64 * d * layers) * tokens
    if c.boundary_prior:
        # La matriz se construye una vez antes de entrenar y el ajuste solo se
        # aplica al evaluar. Reservamos también el coste de preparar la tabla.
        parts["tabla_bpe"] = 32 * c.vocab_size**2 * opt.world
        diagnostics["bytes_tabla_bpe"] = model.forbidden.numel()
    if c.blend_075 and profile != "v51_pilot":
        parts["interpolacion_final"] = 3 * n_total
    flops_6nd_activos = 6 * n_active * tokens
    flops_total = sum(parts.values())
    if max(flops_6nd_activos, flops_total, diagnostics.get("flops_6nd_con_tokens", 0)) > 3 * 10**17:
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
        **diagnostics,
    }


def make_cfg(
    net,
    opt,
    *,
    seed,
    batch_size,
    micro,
    steps,
    cuts,
    compile_attn,
    gamma,
    profile="base",
    lang_ramp=False,
):
    c = net.config
    return dict(
        arquitectura=f"qwen-mini-moe-{profile}"
        if profile in ("v2", "v3", "v31", "v4", "v41", "v5", "v51", "v51_pilot")
        else "qwen-mini-moe",
        **(
            {
                "shared_size": c.shared_size,
                "mezcla_expertos": "sigmoide_normalizada" if c.v51 else "softmax",
                "carga_ema_ponderada": 0.12,
                "atencion": f"flex_hibrida_swa{c.swa_window}_soft_xsa"
                if c.swa_window
                else "flex_causal_documento_soft_xsa",
                "puntero_sufijos": True,
                "wd_cauteloso": True,
                "ademamix": [
                    {
                        "lr": g["peak"],
                        "wd": g["weight_decay"],
                        "betas": list(g["betas"]),
                        "alpha": g["alpha"],
                        "rampa": g["ramp"],
                    }
                    for g in opt.mix.param_groups
                ],
                "z_loss": 1e-4,
                "dropout_por_etapa": V5_DROPOUT,
            }
            if c.v5
            else {}
        ),
        **({"control_router": "integral" if c.integral_router else "signo"} if c.v4 else {}),
        **(
            {
                "filas_por_banco": 2,
                "combinaciones_expertos": math.comb(c.num_experts, c.top_k),
                "aux_router": "paso_anterior_exacto",
                "bloque_ce": CE_CHUNK,
                "lectura_profundidad": list(net.depth_layers) if c.depth_readout else [],
                "capas_lexicas": list(net.lex_layers),
                "swa_window": c.swa_window,
                "relu2_experts": c.relu2_experts,
                "rosa": c.rosa,
                "value_embeds": c.value_embeds,
                "x0_residual": c.x0_residual,
                "polar_express": opt.polar,
                "wd_lexical_tocado": opt.wd_lexical,
                "wd_lexical": opt.wd_lexical,
                "rampa_idioma": bool(lang_ramp),
                "cooldown_aux": opt.cooldown,
            }
            if c.v51
            else {}
        ),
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
                **(
                    {
                        "muon_ple": opt.muon_ple,
                        "nll": "rampa_bpb_idioma_lote" if (c.v51 and lang_ramp) else "sqrt_pesos_router_lote",
                        "residuo_v": True,
                    }
                    if c.v31
                    else {}
                ),
                "canon_retardos": 6 if c.v5 else 2,
                "saltos": c.num_hidden_layers // 2,
            }
            if c.v3
            else {}
        ),
        etapa="piloto" if profile == "v51_pilot" else "minigolfo",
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
        optimizador="normuon-v7-ademamix-adamw"
        if c.v5
        else "adamw"
        if opt.adam_only
        else "normuon-v6-adamw"
        if opt.v6
        else "normuon-v5-adamw",
        wsd={
            "warmup": opt.warmup,
            "estable": 1 - opt.warmup - opt.cooldown,
            "cooldown": opt.cooldown,
            "caida": opt.lr_decay,
            "final": opt.floor,
        },
        router_taper=opt.taper,
        clip=1.0,
        ema_min=0.002 if c.v5 else 0.005,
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


def export_weights(out, name, net, ema):
    """Mezcla solo parámetros. Mantiene los búferes del último corte y la EMA intacta."""
    alpha = net.config.blend_075
    if name != "ck_100" or not alpha:
        return ema
    from safetensors import safe_open

    result = dict(ema)
    # Leer una matriz cada vez en CPU. No duplicar el modelo en la GPU.
    with safe_open(out / "ck_075" / "model.safetensors", framework="pt", device="cpu") as old:
        for key, _ in net.named_parameters():
            current = ema[key].cpu()
            previous = old.get_tensor(key)
            if previous.shape != current.shape or previous.dtype != current.dtype:
                raise ValueError(f"ck_075 incompatible: {key}")
            result[key] = torch.lerp(current, previous, alpha)
    return result


def export(out, name, net, tok, ema):
    tmp = out / (name + ".tmp")
    net.save_pretrained(tmp, state_dict=export_weights(out, name, net, ema))
    tok.save_pretrained(tmp)
    tmp.rename(out / name)
    print("checkpoint", name, flush=True)


V5_DROPOUT = {"primera": [0.10, 0.02], "repeticion": [0.14, 0.03], "final": [0.05, 0.0]}


def v5_schedule(net, i, steps, batch, cooldown):
    phase = "final" if i >= steps * 9 // 10 else "repeticion" if i * batch >= SHARD_ROWS else "primera"
    net.lex_dropout, residual = V5_DROPOUT[phase]
    for layer in net.layers:
        layer.resid_dropout = layer.moe.routed_dropout = residual
    return 1e-4 * min(1.0, (steps - i - 1) / (steps * cooldown))


def raw_metrics(totals):
    """NLL sin pesos por idioma y pasada. Cada fila aporta exactamente T predicciones."""
    data = totals.reshape(2, len(LANG_IDS), 2).tolist()
    report = {}
    nats, count = 0.0, 0
    for phase, values in zip(("primera", "repeticion"), data):
        groups = {}
        for language, (loss, rows_seen) in zip(LANG_IDS, values):
            if rows_seen:
                groups[language] = {
                    "tokens": int(rows_seen) * T,
                    "nll": loss / rows_seen,
                }
                nats += loss
                count += int(rows_seen)
        if groups:
            report[phase] = groups
    return {"nll_sin_pesos": nats / count, "nll_por_idioma": report}


@torch.no_grad()
def pilot_validation(net, tok, samples, device, micro):
    """Solo para pilotos. Las filas siguientes del corpus nunca se usan para actualizar estos pesos."""
    net.eval()
    sums = torch.zeros(len(LANG_IDS), device=device)
    sizes = torch.zeros(len(LANG_IDS), dtype=torch.long)
    for batch in samples.split(micro):
        x = batch[:, :T].to(device, dtype=torch.long)
        y = batch[:, 1 : T + 1]
        labels = batch[:, -2].long()
        *_, raw = net(x, targets=y.to(device, dtype=torch.long), return_z=True, return_rows=True)
        sums.index_add_(0, labels.to(device), raw.float() * T)
        lengths = [len(text.encode("utf-8")) for text in tok.batch_decode(y.tolist(), skip_special_tokens=True)]
        sizes.index_add_(0, labels, torch.tensor(lengths))
    if not sizes.gt(0).all() or not sums.isfinite().all():
        raise ValueError("Validación del piloto incompleta")
    bpb = (sums.cpu().double() / math.log(2) / sizes).tolist()
    return {
        "nll": sums.sum().item() / (len(samples) * T),
        "bpb_aprox_idioma": dict(zip(LANG_IDS, bpb)),
        "bpb_aprox": 0.4 * bpb[0] + 0.2 * sum(bpb[1:]),
    }


def pilot_controls(net, tok, samples, device, micro):
    """Medir cada corrección sobre la misma EMA congelada sin actualizar las tablas."""
    controls = {}
    cfg = net.config
    for field in ("boundary_prior", "prefix_bits"):
        value = getattr(cfg, field)
        if value:
            try:
                setattr(cfg, field, type(value)())
                controls["sin_" + field] = pilot_validation(net, tok, samples, device, micro)
            finally:
                setattr(cfg, field, value)
    return controls


def backward_step(
    forward,
    batch,
    micro,
    rank,
    world,
    device,
    bf16,
    aux_coef,
    *,
    with_lang=False,
    z_coef=None,
    raw_totals=None,
    start_row=0,
    lang_weights=None,
):
    # La media debe ser idéntica en todas las réplicas y microlotes.
    has_lang_ids = raw_totals is not None or lang_weights is not None
    if has_lang_ids and (not with_lang or batch.size(1) != T + 3):
        raise ValueError("Faltan identificadores de idioma para la ponderación o el diagnóstico")
    if raw_totals is not None and z_coef is None:
        raise ValueError("Faltan datos para la NLL sin pesos")
    lang_table = torch.tensor(lang_weights, dtype=torch.float32) if lang_weights is not None else None
    if lang_table is not None:
        weight_mean = lang_table[batch[:, -2].long()].mean().to(device)
        lang_table_dev = lang_table.to(device)
    else:
        weight_mean = batch[:, -1].float().sqrt().mean().to(device) if with_lang else None
        lang_table_dev = None
    model = forward.module if isinstance(forward, DistributedDataParallel) else forward
    global_aux = with_lang and aux_coef > 0 and model.config.v51
    if global_aux:
        router_mean = batch[:, -1].float().mean().to(device)
    chunks = batch[rank::world].split(micro)
    losses = torch.zeros(2 + int(z_coef is not None), device=device)
    for j, chunk in enumerate(chunks):
        xy = chunk.to(device, dtype=torch.long, non_blocking=True)
        kwargs = {}
        if model.config.prefix_bits:
            offsets = start_row + rank + world * (j * micro + torch.arange(len(chunk), device=device))
            kwargs["row_parity"] = offsets % 2
        if with_lang:
            kwargs["weight_mean"] = weight_mean
            kwargs["row_weights"] = xy[:, -1].float()
            xy = xy[:, :-1]
            if has_lang_ids:
                languages, xy = xy[:, -1], xy[:, :-1]
                if raw_totals is not None:
                    kwargs["return_rows"] = True
                if lang_table_dev is not None:
                    kwargs["loss_weights"] = lang_table_dev[languages]
        defer = world > 1 and j + 1 < len(chunks)
        with forward.no_sync() if defer else contextlib.nullcontext():
            with torch.autocast(device.type, torch.bfloat16, enabled=bf16):
                if z_coef is not None:
                    kwargs["return_z"] = True
                result = forward(xy[:, :-1], targets=xy[:, 1:], return_aux=aux_coef > 0, **kwargs)
                if raw_totals is not None:
                    result, raw = result[:3], result[3]
                    # El paso 8.334 puede incluir el final de la primera pasada y el inicio de la segunda.
                    offsets = start_row + rank + world * (j * micro + torch.arange(len(chunk), device=device))
                    groups = languages + len(LANG_IDS) * (offsets >= SHARD_ROWS).long()
                    raw_totals.index_add_(0, groups, torch.stack((raw, torch.ones_like(raw)), 1).float())
                terms = result if aux_coef or z_coef is not None else (result, result.new_zeros(()))
                if global_aux:
                    # El router promedia por peso dentro de cada microlote. Recuperar la media global.
                    aux = terms[1] * (kwargs["row_weights"].mean() / router_mean)
                    terms = (terms[0], aux, *terms[2:])
            scale = len(chunk) / len(batch)
            total = terms[0] + aux_coef * terms[1]
            if z_coef is not None:
                total = total + z_coef * terms[2]
            (total * scale * world).backward()
        losses.add_(torch.stack([term.detach() for term in terms]), alpha=scale)
    return losses


def update_prefix(net, batch, start_row, device):
    # Cada réplica recibe el mismo lote completo. En el paso que cruza
    # la frontera solo se incorporan las filas distintas restantes.
    if start_row < SHARD_ROWS:
        fresh = batch[: SHARD_ROWS - start_row, : T + 1]
        net.prefix.observe(fresh.to(device, dtype=torch.long), start_row)


def sync_router(net, world, gamma, log):
    if world > 1:
        if net.config.v41 or net.config.v51:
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
    lang_ramp=False,
    deadline=None,
    fast_v54=False,
    import_v54=None,
):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    _, steps, cuts = plan(batch_size, world, profile=profile)
    if deadline is not None and (world != 1 or profile == "v51_pilot" or stop is not None):
        raise ValueError("El límite de tiempo requiere una ejecución completa en una GPU")
    if profile == "v51_pilot" and (world != 1 or stop is not None):
        raise ValueError("El piloto requiere una GPU y se ejecuta completo sin --hasta")
    micro = microbatch(batch_size, world, micro)
    stop = steps if stop is None else stop
    min_resume = 0 if profile in ("v51", "v51_pilot") else 1
    if not 1 <= stop <= steps or resume_every < min_resume or not 0 <= gamma < math.inf:
        raise ValueError("--hasta, --resume-every o --router-gamma inválido")
    config = QwenMiniConfig(**(model_cfg or {}))
    if fast_v54 and not (config.v54 and config.relu2_experts and world == 1 and profile == "v51"):
        raise ValueError("--fast-v54 requiere V5.4 completa en una GPU")
    if import_v54 and (not fast_v54 or import_v54.resolve() == out.resolve()):
        raise ValueError("--import-v54 requiere --fast-v54 y una salida distinta")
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
            lang_ramp=lang_ramp,
        )
    if config.v52:
        cfg.update(
            arquitectura="qwen-mini-moe-v52" + ("_pilot" if profile == "v51_pilot" else ""),
            prefijos_bits=config.prefix_bits,
            mezcla_ck075=config.blend_075 if profile != "v51_pilot" else 0.0,
        )
    if config.v53:
        cfg.update(
            arquitectura="qwen-mini-moe-v53" + ("_pilot" if profile == "v51_pilot" else ""),
            doble_residuo=config.dual_residual,
            prefijos_calibrados=config.calibrated_prefix,
            fronteras_bpe=config.boundary_prior,
            ema_rapida=config.fast_ema,
        )
    if config.v54:
        cfg.update(
            arquitectura="qwen-mini-moe-v54" + ("_pilot" if profile == "v51_pilot" else ""),
            longitudes_prefijo=list(model.prefix.lengths) if config.prefix_bits else [],
        )
    if fast_v54:
        cfg["codigo"].update({f: digest(Path(__file__).with_name(f))
                              for f in ("accelerate_v54.py", "ragged_mm.py")})
        cfg["fast_v54"] = True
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
            run_training(out, config, options, cfg, cuts, stop, local, resume_every, tmp_dir, deadline, import_v54)
    finally:
        if world > 1:
            dist.destroy_process_group()


def ema_weight(step, gap, rate, fast):
    """Peso equivalente de la EMA al agrupar varias actualizaciones."""
    if fast:
        # Reducir el peso de los primeros pasos, respetando la tasa mínima
        # y la aceleración final. El producto evita sesgos al cambiar el ritmo.
        return 1 - math.prod(1 - max(10 / (i + 9), rate) for i in range(step - gap + 1, step + 1))
    weight = max(1.0 / step, rate)
    return weight if gap == 1 else 1.0 - (1.0 - weight) ** gap


class TrainingClock:
    """Estimar una vez tras el calentamiento. No extrapolar pausas de Drive."""

    def __init__(self, deadline, start):
        self.deadline = deadline
        self.start = start
        self.sample = None

    def pause(self, step, steps, now, checkpoint):
        if step >= steps:
            return False
        if now >= self.deadline:
            return True
        if checkpoint:
            self.sample = None
        elif step - self.start == 50:
            self.sample = now
        elif self.sample is not None and step - self.start == 200:
            eta = (now - self.sample) * (steps - step) / 150
            print(f"ETA entrenamiento {eta/3600:.2f} h, disponibles {(self.deadline-now)/3600:.2f} h",
                  flush=True)
            return eta > self.deadline - now
        return False


V54_ORIGINAL = "289482c0ae09caa1e926ce1ca95da64e0b9183d4"
V54_ORIGINAL_FILES = {
    "modeling_qwen_moe.py": "fb5b231f7c165970351f79c058e4fc95d55303e57251904a9bc889abb64e986a",
    "train.py": "4672d8b3a873aa6fb2edd25559fc2db3df20d3de968b85af17b8fb2e829a68e2",
    "optim.py": "bebc00bff63a0c9d0c8aff3e78519cd0349d00d4912615e9c39c161a7ff844e0",
}


def validate_v54_import(saved, cfg):
    """Única transición admitida, antes del primer corte, sin cambiar la receta."""
    expected = dict(cfg, codigo=V54_ORIGINAL_FILES)
    if not expected.pop("fast_v54", False) or saved["cfg"] != expected:
        raise ValueError("La receta o los hashes no corresponden a V5.4 289482c")
    if not 0 < saved["step"] < cfg["checkpoints"]["ck_010"] or saved["export"] is not None:
        raise ValueError("Solo se puede importar una pausa anterior a ck_010")
    return {"commit": V54_ORIGINAL, "paso": saved["step"]}


def run_training(out, config, options, cfg, cuts, stop, local, resume_every, tmp_dir, deadline=None,
                 import_v54=None):
    world, steps, batch_size = cfg["gpus"], cfg["pasos"], cfg["lote"]
    rank = dist.get_rank() if world > 1 else 0
    device = torch.device("cuda", local)
    main_rank = rank == 0
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    if config.v4:
        mm = grouped_backend(device, config.hidden_size, config.expert_size, relu2=config.relu2_experts) if bf16 else None
        cfg["dispatch"] = "grouped_mm" if mm is not None else "packed"
        if main_rank:
            print(f"MoE base: {cfg['dispatch']}", flush=True)
    cfg.update(
        gpu=torch.cuda.get_device_name(),
        precision="bf16" if bf16 else "fp32",
        sdpa=["flash", "efficient"],
    )
    if config.v5:
        cfg["sdpa"] = ["flex_attention"]
    if digest(TOKENIZER) != "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55":
        raise ValueError("Tokenizador incorrecto")
    torch.manual_seed(cfg["semilla"])
    torch.set_float32_matmul_precision("highest")
    net = QwenMiniLM(config).to(device).train()
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(TOKENIZER),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    )
    if config.boundary_prior:
        net.forbidden.copy_(boundary_rules(TOKENIZER))
    if config.v3:
        net.forms.copy_(token_forms(tok, extended=config.v51))
    opt = NorMuonV5MoE(net, **options)
    resume, log = out / "resume.pt", out / "log.jsonl"
    pilot = cfg["etapa"] == "piloto"
    start, elapsed, pending, ema = 0, 0.0, None, None
    if (out / "resumen.json").exists():
        raise FileExistsError("La ejecución ya terminó")
    if not resume.exists() and any(out.glob("ck_[0-9][0-9][0-9]")):
        raise ValueError("Hay checkpoints pero falta resume.pt. Recupera el estado o usa otra salida.")
    importing = import_v54 is not None and not resume.exists()
    if importing and (import_v54 / "commit.txt").read_text().strip() != V54_ORIGINAL:
        raise ValueError("Se necesita el estado original de 289482c")
    source = import_v54 / "resume.pt" if importing else resume
    saved = torch.load(source, map_location="cpu", weights_only=True) if source.exists() else None
    if importing:
        if saved is None:
            raise FileNotFoundError(source)
        cfg["origen_v54"] = validate_v54_import(saved, cfg)
    if cfg.get("fast_v54"):
        from accelerate_v54 import configure

        previous = None
        if (out / "receta.json").exists():
            previous = json.loads((out / "receta.json").read_bytes())["kernels_v54"]
        if saved and not importing:
            previous = saved["cfg"]["kernels_v54"]
            if "origen_v54" in saved["cfg"]:
                cfg["origen_v54"] = saved["cfg"]["origen_v54"]
        configure(net, cfg, device, mm, previous)
    if saved is not None:
        if not importing and saved["cfg"] != cfg:
            raise ValueError("Reanudación incompatible. Revisa la receta y la revisión del código.")
        net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        start, elapsed, pending = saved["step"], saved["elapsed"], saved["export"]
        print(f"Reanudando desde paso {start}, {steps-start} pasos pendientes", flush=True)
        if main_rank:
            ema = {k: v.to(device) for k, v in saved["ema"].items() if k != "prefix.slots"}
        del saved
    if start > stop:
        raise ValueError("--hasta es anterior al paso guardado")
    # En V5.1 se compila attn_sublayer completa (solo recompila dos veces al cambiar dropout).
    if cfg["compilar"] and (not config.v5 or config.v51):
        for layer in net.layers:
            layer.attn_sublayer = torch.compile(layer.attn_sublayer, dynamic=False)
    # Los contadores son locales hasta el final de la acumulación; DDP no debe pisarlos.
    forward = DistributedDataParallel(net, device_ids=[local], broadcast_buffers=False) if world > 1 else net
    if main_rank:
        prepare_output(out, cfg, start)
        if importing:
            shutil.copyfile(import_v54 / "log.jsonl", log)
            trim_log(log, start)
        # Los mapas de formas son enteros constantes. Se exportan intactos junto a la EMA.
        state = net.state_dict()
        floating = [k for k, v in state.items() if v.is_floating_point()]
        params = [state[k] for k in floating]
        if ema is None:
            ema = {k: v.clone() for k, v in state.items() if k != "prefix.slots"}
        if config.prefix_bits:
            # Los enteros son la memoria actual, nunca una media o una copia obsoleta.
            ema["prefix.slots"] = state["prefix.slots"]
        averages = [ema[k] for k in floating]
        if pending and not (out / pending).exists():
            export(out, pending, net, tok, ema)
        print(json.dumps(cfg), flush=True)
    if world > 1:
        dist.barrier()
    data = training_batches(start, stop, batch_size, with_lang=config.v3, lang_ids=config.v51)
    raw_totals = torch.zeros(2 * len(LANG_IDS), 2, device=device) if config.v51 else None
    aux_cooldown = cfg.get("cooldown_aux", opt.cooldown)
    t0 = time.monotonic() - elapsed
    window = torch.zeros((), device=device)
    window_start = start
    window_time = elapsed
    ema_last_step = start
    clock = TrainingClock(deadline, start) if deadline is not None else None
    with log.open("a", buffering=1, encoding="utf-8") if main_rank else contextlib.nullcontext() as stream:
        for i in range(start, stop):
            step = i + 1
            save = not pilot and ((resume_every > 0 and step % resume_every == 0) or step in cuts or step == stop)
            logging = step <= 3 or step % 25 == 0 or save or step == stop
            if config.lex_dropout:
                # Mismo descarte al reanudar un paso con la misma topología.
                torch.cuda.manual_seed((cfg["semilla"] + i * world + rank) % 2**64)
            net.zero_grad(set_to_none=True)
            z_coef = v5_schedule(net, i, steps, batch_size, aux_cooldown) if config.v5 else None
            lang_w = v51_lang_weights(i, steps, ramp=cfg.get("rampa_idioma", False)) if config.v51 else None
            batch = next(data)
            sample = logging and cfg.get("fast_v54", False)
            if sample:
                marks = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
                marks[0].record()
            losses = backward_step(
                forward,
                batch,
                cfg["micro"],
                rank,
                world,
                device,
                bf16,
                cfg["aux_loss_coef"],
                with_lang=config.v3,
                z_coef=z_coef,
                raw_totals=raw_totals,
                start_row=i * batch_size,
                lang_weights=lang_w,
            )
            if sample:
                marks[1].record()
            grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            lr = opt.step(i, steps)
            if sample:
                marks[2].record()
            if config.prefix_bits:
                update_prefix(net, batch, i * batch_size, device)
            gamma = router_rate(step, steps, cfg["router_gamma"], opt.taper, aux_cooldown)
            stats = sync_router(net, world, gamma, logging and main_rank)
            window.add_(losses[0])
            if clock and (step - start) % 25 == 0:
                torch.cuda.synchronize()
                if clock.pause(step, steps, time.monotonic(), save):
                    save = logging = True
                    stop = step
            if main_rank:
                ema_rate = cfg["ema_min"]
                in_tail = config.v51 and step > steps * 9 // 10
                if in_tail:
                    # Acelerar el seguimiento EMA en el último 10 % para evitar retardo tras el enfriamiento.
                    tail = (step - steps * 9 // 10) / max(1, steps - steps * 9 // 10)
                    ema_rate = ema_rate + tail * (0.015 - ema_rate)
                # En la meseta de V5.1 actualizar cada 4 pasos con tasa equivalente 1-(1-r)^k (ahorra 70 % de HBM).
                do_ema = (not config.v51) or step <= 100 or in_tail or save or (step - ema_last_step >= 4)
                if do_ema:
                    gap = max(1, step - ema_last_step)
                    eff_rate = ema_weight(step, gap, ema_rate, config.fast_ema)
                    torch._foreach_lerp_(averages, params, eff_rate)
                    ema_last_step = step
            if logging:
                if sample:
                    marks[3].record()
                peak = torch.tensor(torch.cuda.max_memory_allocated(), device=device)
                if world > 1:
                    dist.all_reduce(losses)
                    dist.all_reduce(window)
                    if raw_totals is not None:
                        dist.all_reduce(raw_totals)
                    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
                if main_rank:
                    torch.cuda.synchronize()
                    elapsed = time.monotonic() - t0
                    nll, aux, *z = losses.tolist()
                    rec = dict(
                        paso=step,
                        tokens=step * batch_size * T,
                        **row_counts(step * batch_size),
                        perdida=nll,
                        perdida_media=window.item() / (step - window_start),
                        **(raw_metrics(raw_totals) if raw_totals is not None else {}),
                        pasos_media=step - window_start,
                        perdida_aux=aux,
                        **(
                            {
                                "z": z[0],
                                "z_coef": z_coef,
                                "lex_dropout": net.lex_dropout,
                                "resid_dropout": net.layers[0].resid_dropout,
                            }
                            if config.v5
                            else {}
                        ),
                        grad=grad.item(),
                        lr=lr,
                        lr_experts=lr if opt.adam_only else opt.lr_experts * opt.lr_scale(i, steps),
                        router_gamma=gamma,
                        segundos=elapsed,
                        tokens_s_ventana=round((step - window_start) * batch_size * T / (elapsed - window_time)),
                        vram_gib=peak.item() / 2**30,
                        **stats,
                    )
                    if sample:
                        rec["ms_paso_muestreado"] = {
                            key: round(a.elapsed_time(b), 2)
                            for key, a, b in zip(("red", "opt", "memoria_ema"), marks[:-1], marks[1:], strict=True)
                        }
                    print(json.dumps(rec, allow_nan=False), file=stream)
                    del rec["asignaciones_por_capa"]
                    print(json.dumps(rec, allow_nan=False), flush=True)
                    window_time = elapsed
                window.zero_()
                if raw_totals is not None:
                    raw_totals.zero_()
                window_start = step
            if save:
                if main_rank:
                    name = f"ck_{cuts[step]:03d}" if step in cuts else None
                    if step == stop and name is None and deadline is None:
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
                if deadline is not None and step == stop and step < steps:
                    raise SystemExit("Tiempo insuficiente. Estado guardado en resume.pt para continuar.")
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
        if pilot:
            samples = torch.cat(
                list(
                    row_chunks(
                        PILOT_ROWS,
                        PILOT_ROWS + PILOT_VALIDATION_ROWS,
                        with_lang=True,
                        lang_ids=True,
                    )
                )
            )
            summary["validacion_filas"] = len(samples)
            summary["validacion"] = pilot_validation(net, tok, samples, device, cfg["micro"])
            net.load_state_dict(ema)
            summary["validacion_ema"] = pilot_validation(net, tok, samples, device, cfg["micro"])
            if config.v53:
                summary["controles_ema"] = pilot_controls(net, tok, samples, device, cfg["micro"])
        write_json(out / "resumen.json", summary)
        print(json.dumps(summary), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--recipe",
        choices=("original", "tuned", *sorted(SPARSE_TRIALS.keys() | V2_TRIALS.keys())),
    )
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
        "--v4",
        dest="profile",
        action="store_const",
        const="v4",
        help="16 capas, MoE 32 top-3 y 680 M de tokens",
    )
    profiles.add_argument(
        "--v41",
        dest="profile",
        action="store_const",
        const="v41",
        help="V4.1 con router adaptativo y NorMuon V6",
    )
    profiles.add_argument(
        "--v5",
        dest="profile",
        action="store_const",
        const="v5",
        help="18 capas, top-3 de 48, NorMuon V7 y AdEMAMix",
    )
    profiles.add_argument(
        "--v51",
        dest="profile",
        action="store_const",
        const="v51",
        help="18 capas, SWA-256 híbrida, ROSA, VE, ReLU² top-5/80 y Polar Express",
    )
    profiles.add_argument(
        "--v52",
        dest="profile",
        action="store_const",
        const="v52",
        help="SWA-128, 128 expertos, Polar Express 5/5, memoria de prefijos y mezcla final",
    )
    profiles.add_argument(
        "--v53", dest="profile", action="store_const", const="v53",
        help="Prefijos calibrados, segundo flujo opcional, corrección BPE y arranque rápido de EMA",
    )
    profiles.add_argument(
        "--v54", dest="profile", action="store_const", const="v54",
        help="144 expertos, lote 50, doble residuo y prefijos exactos de hasta ocho tokens",
    )
    ap.add_argument("--train-seconds", type=int, help="Tiempo disponible antes de reservar guardado y evaluación")
    ap.add_argument("--fast-v54", action="store_true", help="Medir y seleccionar kernels V5.4 en GPU")
    ap.add_argument("--import-v54", type=Path, help="Continuar una pausa de 289482c en una carpeta nueva")
    ap.add_argument("--dual-residual", action="store_true", help="Probar el flujo ortogonal adicional de V5.3")
    ap.add_argument("--no-boundary-prior", action="store_true")
    ap.add_argument("--no-fast-ema", action="store_true")
    ap.add_argument("--legacy-prefix", action="store_true", help="Usar la memoria original de V5.2 en V5.3")
    ap.add_argument("--no-prefix-memory", action="store_true", help="Control V5.2 sin memoria externa")
    ap.add_argument("--no-blend", action="store_true", help="Control V5.2 sin interpolación final")
    ap.add_argument("--router-sign", action="store_true", help="Control V4 con el sesgo de V3.1")
    ap.add_argument(
        "--no-depth-readout",
        action="store_true",
        help="Control V5.1 con lectura solo de la última capa",
    )
    ap.add_argument("--no-swa", action="store_true", help="Control V5.1 sin ventana deslizante híbrida")
    ap.add_argument("--no-rosa", action="store_true", help="Control V5.1 sin inyección ROSA en el tronco")
    ap.add_argument("--no-value-embeds", action="store_true", help="Control V5.1 sin Value Embeddings")
    ap.add_argument("--no-relu2", action="store_true", help="Control V5.1 con expertos SwiGLU")
    ap.add_argument("--lang-ramp", dest="lang_ramp", action=argparse.BooleanOptionalAction)
    ap.add_argument(
        "--muon-ple",
        action="store_true",
        help="NorMuon por capa en la tabla PLE de V3.1 o V4",
    )
    ap.set_defaults(profile="base")
    ap.add_argument("--semilla", type=int, default=101)
    ap.add_argument("--lote", type=int)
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
    ap.add_argument("--lr-decay", choices=("1-sqrt", "linear"))
    ap.add_argument("--wd-lexical", type=float)
    ap.add_argument(
        "--pilot-v51",
        action="store_true",
        help="Diagnóstico independiente de 60M sin examen ni checkpoints",
    )
    ap.add_argument("--router-taper", dest="taper", action=argparse.BooleanOptionalAction)
    ap.add_argument("--wd-muon", type=float)
    ap.add_argument("--ns-trunk", type=int)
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
    ap.add_argument("--resume-every", type=int)
    ap.add_argument("--tmp-dir", type=Path)
    args = ap.parse_args(argv)
    v54 = args.profile == "v54"
    if args.train_seconds is not None and (not v54 or args.train_seconds <= 0):
        raise ValueError("--train-seconds requiere --v54 y un número positivo de segundos")
    v53 = v54 or args.profile == "v53"
    if not v53 and (args.dual_residual or args.no_boundary_prior or args.no_fast_ema or args.legacy_prefix):
        raise ValueError("Los controles de V5.3 requieren --v53")
    if args.no_prefix_memory and args.legacy_prefix:
        raise ValueError("Elige memoria V5.2 o sin memoria")
    v52 = v53 or args.profile == "v52"
    if v52:
        # Comparte la receta, cortes y controles de V5.1.
        args.profile = "v51"
        if args.ns_experts is None:
            args.ns_experts = 5
        if args.ns_trunk is None:
            args.ns_trunk = 5
    elif args.no_prefix_memory or args.no_blend:
        raise ValueError("--no-prefix-memory y --no-blend requieren --v52 o --v53")
    if args.router_sign and args.profile != "v4":
        raise ValueError("--router-sign requiere --v4")
    use_v7 = args.profile in ("v5", "v51")
    if args.profile != "v51" and (
        args.lr_decay is not None
        or args.wd_lexical is not None
        or args.pilot_v51
        or args.no_swa
        or args.no_rosa
        or args.no_value_embeds
        or args.no_relu2
        or args.lang_ramp is not None
    ):
        raise ValueError("--lr-decay, --wd-lexical, --pilot-v51 y los controles V5.1 requieren --v51")
    if args.lote is None:
        args.lote = 50 if v54 else 60 if use_v7 else 40
    if args.ns_trunk is None:
        args.ns_trunk = 4 if args.profile == "v51" else 5
    if args.resume_every is None:
        # En V5.1 resume.pt solo se guarda junto a cada checkpoint/corte para evitar escrituras excesivas en Drive.
        args.resume_every = 0 if args.profile == "v51" else 1250
    lang_ramp = (True if args.lang_ramp is None else args.lang_ramp) if args.profile == "v51" else False
    args.recipe = args.recipe or (
        "balanced_decay" if args.profile in ("v2", "v3", "v31", "v4", "v41") or use_v7 else "tuned"
    )
    if args.profile in ("v3", "v31", "v4", "v41") or use_v7:
        if args.recipe != "balanced_decay":
            raise ValueError("V3 parte de balanced_decay")
        overrides = BALANCED | {"aux": 0.005}
        if use_v7:
            if args.sin_compilar:
                raise ValueError("V5 necesita FlexAttention compilada para respetar el presupuesto")
            overrides.update(
                lr_muon=0.012,
                lr_experts=0.015,
                wd_muon=0.03,
                cooldown=0.40,
                taper=False,
            )
            if args.profile == "v51":
                overrides.update(cooldown=0.30, lr_decay="1-sqrt", wd_lexical=0.02, aux=0.002)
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
        "lr_decay",
        "wd_lexical",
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
            "v5": V5,
            "v51": V54 if v54 else V53 if v53 else V52 if v52 else V51,
        }[args.profile],
        "pointer_heads": args.pointer_heads,
        "pointer_dim": args.pointer_dim,
        "aux_loss_coef": overrides.pop("aux", 0.01),
    }
    if v52:
        if args.no_prefix_memory:
            model_cfg["prefix_bits"] = 0
        if args.no_blend or args.pilot_v51:
            model_cfg["blend_075"] = 0.0
    if v53:
        model_cfg.update(
            calibrated_prefix=not (args.legacy_prefix or args.no_prefix_memory),
            dual_residual=v54 or args.dual_residual,
            boundary_prior=not args.no_boundary_prior,
            fast_ema=not args.no_fast_ema,
        )
    if args.no_depth_readout:
        if args.profile != "v51":
            raise ValueError("--no-depth-readout requiere --v51")
        model_cfg["depth_readout"] = False
    if args.no_swa:
        model_cfg["swa_window"] = 0
    if args.no_rosa:
        model_cfg["rosa"] = False
    if args.no_value_embeds:
        model_cfg["value_embeds"] = False
    if args.no_relu2:
        model_cfg["relu2_experts"] = False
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
    variant = "adamw" if args.adam_only else "v7" if use_v7 else "v6" if args.profile == "v41" else "v5"
    if v52:
        variant += "-v54" if v54 else "-v53" if v53 else "-v52"
        if v53:
            for flag in ("dual_residual", "no_boundary_prior", "no_fast_ema", "legacy_prefix"):
                if getattr(args, flag):
                    variant += "-" + flag.replace("_", "")
        if args.no_prefix_memory:
            variant += "-noprefix"
        if args.no_blend:
            variant += "-noblend"
    elif args.profile != "base":
        variant += "-" + args.profile + ("-muon-ple" if args.muon_ple else "")
    if args.router_sign:
        variant += "-sign"
    if args.no_depth_readout:
        variant += "-last"
    if args.profile == "v51":
        variant += (
            f"-e{model_cfg['num_experts']}-lr{overrides['lr_experts']}-b{args.lote}"
            f"-{overrides['lr_decay']}-{overrides['cooldown']}-wd{overrides['wd_lexical']}"
        )
        if not lang_ramp:
            variant += "-flatlang"
    if args.pilot_v51:
        variant += "-pilot"
    if args.fast_v54:
        variant += "-fast"
    return train(
        args.salida or ROOT / f"resultados/qwen-mini-{variant}-{args.recipe}/s{args.semilla}",
        seed=args.semilla,
        profile="v51_pilot" if args.pilot_v51 else args.profile,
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
        lang_ramp=lang_ramp,
        deadline=time.monotonic() + args.train_seconds if args.train_seconds else None,
        fast_v54=args.fast_v54,
        import_v54=args.import_v54,
    )


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

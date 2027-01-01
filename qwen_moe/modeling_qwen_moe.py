"""MoE inspirado en Qwen3, con PLE, memoria de n-gramas y copia causal."""

import math
from functools import cache

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput


class QwenMiniConfig(PretrainedConfig):
    model_type = "qwen_moe"

    def __init__(self, **kw):
        super().__init__(
            **(
                {
                    "vocab_size": 16384,
                    "hidden_size": 768,
                    "num_hidden_layers": 12,
                    "num_attention_heads": 12,
                    "num_key_value_heads": 4,
                    "head_dim": 64,
                    "num_experts": 16,
                    "top_k": 2,
                    "expert_size": 640,
                    "packed_experts": False,
                    "v3": False,
                    "v31": False,
                    "integral_router": False,
                    "v4": False,
                    "v41": False,
                    "v5": False,
                    "v51": False,
                    "v52": False,
                    "v53": False,
                    "v54": False,
                    "boundary_prior": False,
                    "fast_ema": False,
                    "dual_residual": False,
                    "calibrated_prefix": False,
                    "prefix_bits": 0,
                    "blend_075": 0.0,
                    "depth_readout": False,
                    "swa_window": 0,
                    "relu2_experts": False,
                    "rosa": False,
                    "value_embeds": False,
                    "x0_residual": False,
                    "shared_size": 352,
                    "lex_dropout": 0.0,
                    "pointer_heads": 4,
                    "pointer_dim": 32,
                    "buckets": 65536,
                    "memory_dim": 32,
                    "ple_dim": 32,
                    "aux_loss_coef": 0.01,
                    "rope_theta": 10000.0,
                    "max_position_embeddings": 1000,
                    "bos_token_id": 0,
                    "eos_token_id": 1,
                    "use_cache": False,
                    "tie_word_embeddings": False,
                }
                | kw
            )
        )
        for name in (
            "vocab_size",
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "ple_dim",
            "buckets",
            "memory_dim",
            "num_experts",
            "top_k",
            "expert_size",
            "shared_size",
            "pointer_heads",
            "pointer_dim",
            "max_position_embeddings",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} debe ser un entero positivo")
        if type(self.swa_window) is not int or self.swa_window < 0:
            raise ValueError("swa_window debe ser un entero no negativo")
        if (self.boundary_prior or self.fast_ema) and not self.v53:
            raise ValueError("La corrección de fronteras y EMA rápida requieren V5.3")
        if self.v54 and not self.v53:
            raise ValueError("V5.4 requiere la base V5.3")
        if self.v53 and not self.v52:
            raise ValueError("V5.3 requiere la base V5.2")
        if self.dual_residual and not (self.v53 and self.relu2_experts):
            raise ValueError("Los dos flujos requieren V5.3 con expertos ReLU²")
        if self.calibrated_prefix and not (self.v53 and self.prefix_bits):
            raise ValueError("La calibración requiere V5.3 con memoria de prefijos")
        if self.v52 and not self.v51:
            raise ValueError("V5.2 requiere la base V5.1")
        if self.prefix_bits and (not self.v51 or type(self.prefix_bits) is not int or not 19 <= self.prefix_bits <= 23):
            raise ValueError("La memoria de prefijos requiere V5.1 y 19..23 bits")
        if not 0 <= self.blend_075 <= 1 or (self.blend_075 and not self.v51):
            raise ValueError("Mezcla de cortes inválida")
        if self.depth_readout and (not self.v51 or self.num_hidden_layers < 4):
            raise ValueError("La lectura por profundidad requiere V5.1 con al menos cuatro capas")
        if (self.swa_window or self.relu2_experts or self.rosa or self.value_embeds or self.x0_residual) and not self.v51:
            raise ValueError("Las mejoras SWA, ReLU², ROSA, VE y x0 requieren V5.1")
        if self.v51 and (
            not self.v5
            or self.memory_dim % 2
            or self.vocab_size > 16384
            or not 1 < self.buckets <= 524288
            or self.buckets & (self.buckets - 1)
        ):
            raise ValueError("V5.1 requiere V5, dos mitades léxicas, vocabulario de 14 bits y bancos de hasta 19 bits")
        if self.v5 and (not self.v4 or self.v41 or not self.integral_router or self.top_k < 2):
            raise ValueError("V5 requiere V4, control integral y al menos dos expertos seleccionados")
        if self.v41 and not (self.v4 and self.integral_router):
            raise ValueError("V4.1 requiere V4 y control integral")
        if self.v4 and not self.v31:
            raise ValueError("V4 requiere la base V3.1")
        if self.v31 and not self.v3:
            raise ValueError("V3.1 requiere V3")
        if self.integral_router and not self.v3:
            raise ValueError("El control integral requiere recuentos ponderados")
        if self.v3 and (not self.packed_experts or self.num_hidden_layers % 2):
            raise ValueError("V3 requiere expertos empaquetados y un número par de capas")
        if not 0 <= self.lex_dropout < 1:
            raise ValueError("Probabilidad de descarte inválida")
        if self.num_hidden_layers < 2 or self.max_position_embeddings != 1000:
            raise ValueError("Se requieren al menos dos capas y ventana de 1.000")
        if type(self.aux_loss_coef) not in (
            int,
            float,
        ) or not 0 <= self.aux_loss_coef < float("inf"):
            raise ValueError("aux_loss_coef debe ser finito y no negativo")
        if self.top_k > self.num_experts:
            raise ValueError("top_k no puede superar num_experts")
        if (not self.v5 and self.hidden_size != self.num_attention_heads * self.head_dim) or self.head_dim % 2:
            raise ValueError("Ancho incompatible con las cabezas o con RoPE")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("Las cabezas KV deben dividir las cabezas Q")


def norm(x):
    return F.rms_norm(x, (x.size(-1),), eps=1e-6).to(x.dtype)


class RMSNorm(nn.RMSNorm):
    def forward(self, x):
        return F.rms_norm(x, self.normalized_shape, self.weight.to(x.dtype), self.eps).to(x.dtype)


def rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)


def lexical_ids(ids, eos, buckets):
    """Dos índices independientes por orden, sin vecinos de otro documento o fila."""
    prev = F.pad(ids[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
    older = F.pad(prev[:, :-1], (1, 0), value=eos).masked_fill(prev == eos, eos)
    keys = []
    for a, b, c in (
        (64513, 92821, 0),
        (101111, 65537, 0),
        (7919, 104729, 131071),
        (524287, 196613, 99991),
    ):
        code = (ids * a) ^ (prev * b) ^ (older * c)
        keys.append((code ^ (code >> 16)) % buckets + len(keys) * buckets)
    return torch.stack(keys, -1)


def paired_keys(codes, buckets):
    """Dos direcciones por banco. Se conservan los 28 bits de los pares con 2×19 bits."""
    bits = buckets.bit_length() - 1
    mask = buckets * buckets - 1
    # Antes de separar mitades, plegar los bits altos de los contextos de tres y cuatro tokens.
    # Las multiplicaciones impares y los XOR desplazados permutan los códigos de 2*bits.
    x = (codes ^ (codes >> (2 * bits))) & mask
    x = (x * 13272179) & mask
    x = ((x ^ (x >> bits)) * 15485863) & mask
    x = x ^ (x >> bits)
    halves = torch.stack((x & (buckets - 1), x >> bits), -1).flatten(-2)
    return halves + torch.arange(halves.size(-1), device=codes.device) * buckets


def lexical_v3(ids, eos, buckets, forms, *, extended=False, ending_pair=False, paired=False):
    """Seis u ocho bancos, sin cruzar filas ni documentos."""

    def lag(x):
        return F.pad(x[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)

    prev = lag(ids)
    older = lag(prev)
    if forms.size(-1) >= 4:
        canonical, ending, stem, folded_form = forms[ids].unbind(-1)
    else:
        canonical, ending = forms[ids].unbind(-1)
        stem, folded_form = canonical, canonical
    left = lag(canonical)
    two = lag(left)
    three = lag(two)
    if paired:
        # Cada componente procede del vocabulario oficial de 16.384 IDs.
        pair = ids.long() | (prev.long() << 14)
        canon_pair = canonical | (left << 14)
        canon_three = canon_pair | (two << 28)
        if forms.size(-1) >= 4:
            f_left = lag(folded_form)
            f_two = lag(f_left)
            bank6 = folded_form | (f_left << 14) | (f_two << 28)
            bank7 = ending | (lag(stem) << 14)
        else:
            bank6 = canon_three
            bank7 = ending | (left << 14)
        codes = torch.stack(
            (
                pair,
                pair | (older.long() << 28),
                canon_pair,
                canon_three | (three << 42),
                ids.long() | (older.long() << 14),
                ending | (lag(ending) << 14),
                bank6,
                bank7,
            ),
            -1,
        )
        return paired_keys(codes, buckets)
    raw = (ids * 64513) ^ (prev * 92821)
    folded = (canonical * 7919) ^ (left * 104729)
    keys = (
        raw,
        raw ^ (older * 131071),
        folded,
        folded ^ (two * 65537) ^ (three * 99991),
        (ids * 524287) ^ (older * 196613),
        (ending * 92821) ^ (lag(ending) * 64513) if ending_pair else ending,
    )
    if extended:
        # Trigrama canónico y terminación condicionada por el token anterior.
        keys += (folded ^ (two * 224737), (ending * 100003) ^ (left * 196613))
    return torch.stack([((v ^ (v >> 16)) % buckets) + i * buckets for i, v in enumerate(keys)], -1)


def suffix_copy(ids, allowed, pointer, logits, eos):
    """En t solo se copia el sucesor j de un sufijo previo cuando j <= t."""
    same = ids[:, :, None].eq(ids[:, None, :]) & ids.ne(eos)[:, :, None]
    # Las columnas son posiciones de sucesores. También se exige que el contexto sea del documento.
    first = F.pad((same & allowed)[:, :, :-1], (1, 0)) & allowed
    matches = [first]
    for _ in range(2):
        matches.append(first & F.pad(matches[-1][:, :-1, :-1], (1, 0, 1, 0)))
    counts = torch.stack([mask.sum(-1, dtype=torch.float32) for mask in matches], -1)
    # El puntero aprendido siempre está disponible, incluso sin coincidencias.
    choices = logits.float().masked_fill(F.pad(counts.eq(0), (1, 0)), -torch.inf).softmax(-1)
    mixed = pointer * choices[..., :1]
    mass = choices[..., 1:] / counts.clamp_min(1)
    for i, mask in enumerate(matches):
        mixed = mixed + mask * mass[..., i : i + 1]
    return mixed


COPY_ORDERS = (1, 2, 3, 4, 6)
ROSA_MAX = 12


@torch.no_grad()
def copy_statistics(mask, bins, pointer, positions, recency=None):
    """Histograma exacto por sucesor. Cada ID usa su primera posición como índice."""
    counts = mask.sum(-1, dtype=torch.float32)
    weights = mask.float() if recency is None else mask * recency
    mass = counts if recency is None else weights.sum(-1)
    hist = torch.zeros_like(pointer).scatter_add_(-1, bins, weights)
    hist.div_(mass.clamp_min(1e-12).unsqueeze(-1))
    peak = hist.amax(-1)
    agreement = (pointer * hist.gather(-1, bins)).sum(-1)
    entropy = -torch.special.xlogy(hist, hist).sum(-1)
    latest = torch.where(mask, positions, -1).amax(-1)
    distance = (positions - latest).float().log1p().masked_fill(counts == 0, 0)
    return mass, torch.stack((counts.log1p(), peak, entropy, distance, agreement), -1)


@torch.no_grad()
def suffix_and_rosa(ids, allowed, eos, canonical, *, rosa=False, max_pos=1000):
    """Máscaras de sufijos y (opcionalmente) coincidencia causal más larga ROSA sin cruzar documentos."""
    same = ids[:, :, None].eq(ids[:, None, :]) & ids.ne(eos)[:, :, None]
    first = F.pad((same & allowed)[:, :, :-1], (1, 0)) & allowed
    masks = []
    match = first
    limit = max(COPY_ORDERS[-1], ROSA_MAX) if rosa else COPY_ORDERS[-1]
    depth = torch.zeros(ids.size(0), ids.size(1), ids.size(1), device=ids.device, dtype=torch.int16) if rosa else None
    for order in range(1, limit + 1):
        if order > 1:
            match = first & F.pad(match[:, :-1, :-1], (1, 0, 1, 0))
        if order in COPY_ORDERS:
            masks.append(match)
        if rosa:
            depth.add_(match)
    if canonical is not None:
        # Buscar por forma normalizada, copiar siempre el ID original del sucesor.
        same_c = canonical[:, :, None].eq(canonical[:, None, :]) & ids.ne(eos)[:, :, None]
        folded = F.pad((same_c & allowed)[:, :, :-1], (1, 0)) & allowed
        bigram = folded & F.pad(folded[:, :-1, :-1], (1, 0, 1, 0))
        masks.append(bigram)
    if not rosa:
        return masks, None
    t = ids.size(1)
    pos = torch.arange(t, device=ids.device, dtype=torch.int32)
    # Mayor longitud primero; empates resueltos por el sucesor más reciente.
    score = depth.to(torch.int32) * (t + 1) + pos[None, None, :]
    best_score, best_j = score.masked_fill(depth == 0, -1).max(dim=-1)
    hit = best_score >= 0
    safe_j = best_j.clamp_min(0)
    rosa_len = depth.gather(-1, safe_j.unsqueeze(-1)).squeeze(-1).long().clamp_max(ROSA_MAX)
    rosa_tok = ids.gather(1, safe_j)
    dist = (pos[None, :] - safe_j.to(torch.int32)).clamp_min(0).float()
    rosa_dist = (dist.log1p() * (16 / math.log1p(max_pos))).long().clamp_max(15)
    return masks, (rosa_tok, rosa_len, rosa_dist, hit)


@cache
def compiled_suffix_and_rosa():
    return torch.compile(suffix_and_rosa, dynamic=False)


@cache
@torch.no_grad()
def _position_cache(t, head_dim, rope_theta, max_pos, device):
    """Cachea pos, cos/sin de RoPE, cubos de distancia y recencia (idéntico en cada paso)."""
    pos = torch.arange(t, device=device)
    half = head_dim // 2
    phase = pos[:, None] * rope_theta ** (-torch.arange(half, device=device) / half)
    cos, sin = phase.cos(), phase.sin()
    distance = (pos[:, None] - pos[None, :]).clamp_min(0).float()
    bucket = (distance.log1p() * (16 / math.log1p(max_pos))).long().clamp_max(15)
    recency = (1 + distance / 16).rsqrt()
    return pos, cos, sin, bucket, recency


def suffix_masks(ids, allowed, eos, canonical):
    """En (t,j) se compara el contexto de t con el que precedió al sucesor j."""
    return suffix_and_rosa(ids, allowed, eos, canonical, rosa=False)[0]


def adaptive_copy(
    ids,
    allowed,
    pointer,
    logits,
    eos,
    confidence,
    vocab,
    canonical=None,
    recency=None,
    masks=None,
    raw_inputs=False,
):
    b, t = ids.shape
    pos = torch.arange(t, device=ids.device)
    first_pos = ids.new_full((b, vocab), t)
    first_pos.scatter_reduce_(1, ids, pos.expand_as(ids), reduce="amin")
    bins = first_pos.gather(1, ids)[:, None, :].expand(-1, t, -1)
    if masks is None:
        masks = suffix_masks(ids, allowed, eos, canonical)
    stats = [copy_statistics(mask, bins, pointer, pos, recency) for mask in masks]
    counts, features = zip(*stats)
    counts = torch.stack(counts, -1)
    features = torch.stack(features, -2)
    # La disponibilidad de cada orden también codifica el sufijo más largo.
    inputs = features.flatten(-2)
    if raw_inputs:
        inputs = torch.cat((inputs, counts.gt(0).float()), -1)
    if canonical is not None:
        with torch.no_grad():
            # Sumar posiciones que predicen el mismo ID antes de medir la certeza.
            hist = torch.zeros_like(pointer).scatter_add_(-1, bins, pointer)
            certainty = torch.stack((hist.amax(-1), hist.square().sum(-1)), -1)
        inputs = torch.cat((inputs, certainty), -1)
    # En V5.1 las características ya están acotadas O(1); evitar el salto 4× de norm(inputs) sin coincidencias.
    conf_in = inputs if (raw_inputs or recency is None) else norm(inputs)
    delta = confidence(conf_in).float()
    scores = logits.float() + delta[..., :-1]
    unavailable = F.pad(counts.eq(0), (1, 0))
    scores = scores.masked_fill(unavailable, -torch.inf)
    choices = scores.softmax(-1)
    mass = choices[..., 1:] / counts.clamp_min(1e-12)
    pointer_part = pointer * choices[..., :1]
    suffix = pointer_part if recency is None else 0
    for i, mask in enumerate(masks):
        suffix = suffix + mask * mass[..., i : i + 1]
    # La recencia es común a los seis órdenes. No guardar seis matrices FP32 para backward.
    mixed = suffix if recency is None else pointer_part + suffix * recency
    correction = delta[..., -1]
    if canonical is not None:
        # Softmax conjunto con vocabulario. Promediar la evidencia evita premiar
        # la mera disponibilidad de más órdenes cuando los logits son cero.
        correction = correction + scores.logsumexp(-1) - (~unavailable).sum(-1).float().log()
    return mixed, correction


def canon(x, taps, valid):
    """Convolución causal residual por canal con reinicio en EOS."""
    out = prev = x
    for tap in taps.to(x.dtype).unbind():
        prev = F.pad(prev[:, :-1], (0, 0, 1, 0)) * valid
        out = out + tap * prev
    return out


def dispatch_experts(rows, counts, up, gate, down):
    """SwiGLU sin relleno ni descarte. Una lectura de tamaños por capa."""
    groups = zip(rows.split(counts.tolist()), up.unbind(), gate.unbind(), down.unbind())
    return torch.cat([F.linear(F.silu(F.linear(x, g)) * F.linear(x, u), d) for x, u, g, d in groups if len(x)])


def grouped_experts(rows, counts, weights, down, mm):
    offsets = counts.cumsum(0, dtype=torch.int32)
    gu = mm(rows, weights.to(rows.dtype).mT, offs=offsets)
    gate, up = gu.chunk(2, dim=-1)
    return mm(F.silu(gate) * up, down.to(rows.dtype).mT, offs=offsets)


def grouped_experts_relu2(rows, counts, up, down, mm):
    offsets = counts.cumsum(0, dtype=torch.int32)
    h = F.relu(mm(rows, up.to(rows.dtype).mT, offs=offsets)).square()
    # Autocast de CUDA puede promover square a FP32. grouped_mm exige tipos idénticos.
    return mm(h.to(rows.dtype), down.to(rows.dtype).mT, offs=offsets)


@cache
def grouped_backend(device, width, hidden, relu2=False):
    """Probar la activación del modelo y su backward con autocast y un experto vacío."""
    mm = getattr(F, "grouped_mm", None) or getattr(torch, "_grouped_mm", None)
    if mm is None or device.type != "cuda" or width % 16 or hidden % 16:
        return None
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False),
    ):
        opts = {"device": device, "requires_grad": True}
        x = torch.ones(17, width, dtype=torch.bfloat16, **opts)
        gu = torch.full((3, hidden if relu2 else 2 * hidden, width), 1 / width, **opts)
        down = torch.full((3, width, hidden), 1 / hidden, **opts)
        counts = torch.tensor([1, 0, 16], device=device)
        try:
            kernel = grouped_experts_relu2 if relu2 else grouped_experts
            result = kernel(x, counts, gu, down, mm)
            grads = torch.autograd.grad(result.float().sum(), (x, gu, down))
            if not all(g.isfinite().all() for g in grads) or grads[1][1].count_nonzero():
                return None
        except torch.cuda.OutOfMemoryError:
            raise
        except (RuntimeError, TypeError, NotImplementedError):
            return None
    return mm


def dispatch_packed(rows, counts, gate_up, down, *, grouped=False):
    """Dos proyecciones por experto. La vista no concatena pesos ni cambia los grupos de NorMuon."""
    weights = gate_up.view(len(down), -1, gate_up.size(-1))
    if grouped and rows.is_cuda and rows.dtype == torch.bfloat16:
        mm = grouped_backend(rows.device, rows.size(-1), down.size(-1))
        if mm is not None:
            return grouped_experts(rows, counts, weights, down, mm)
    outputs = []
    for x, gu, d in zip(rows.split(counts.tolist()), weights.unbind(), down.unbind(), strict=True):
        if len(x):
            gate, up = F.linear(x, gu).chunk(2, dim=-1)
            outputs.append(F.linear(F.silu(gate) * up, d))
    return torch.cat(outputs)


def dispatch_relu2(rows, counts, up, down, *, grouped=False):
    """Dos proyecciones ReLU² por experto, 1,5× más ancho por FLOP."""
    if grouped and rows.is_cuda and rows.dtype == torch.bfloat16:
        mm = grouped_backend(rows.device, rows.size(-1), down.size(-1), relu2=True)
        if mm is not None:
            return grouped_experts_relu2(rows, counts, up, down, mm)
    outputs = []
    for x, u, d in zip(rows.split(counts.tolist()), up.unbind(), down.unbind(), strict=True):
        if len(x):
            outputs.append(F.linear(F.relu(F.linear(x, u)).square(), d))
    return torch.cat(outputs)


def router_error(counts, weighted):
    """Error relativo por capa. El sesgo acumula solo el error de pasos ya terminados."""
    raw = counts.float() / counts.float().mean(-1, keepdim=True).clamp_min(1e-12)
    target = weighted / weighted.mean(-1, keepdim=True).clamp_min(1e-12)
    error = (1 - 0.5 * (raw + target)).clamp(-2, 1)
    return error - error.mean(-1, keepdim=True)


class SparseMoE(nn.Module):
    """Solo expertos enrutados. El sesgo de carga afecta a la selección, no a la mezcla."""

    def __init__(self, c):
        super().__init__()
        d = c.hidden_size
        self.num_experts = c.num_experts
        self.top_k = c.top_k
        self.grouped = c.v4
        self.training_mm = None
        self.relu2 = c.relu2_experts
        self.dual_residual = c.dual_residual
        self.sigmoid_mix = c.v41 or c.v51
        self.norm_router = c.v51
        self.router = nn.Linear(d, c.num_experts, False)
        # La dimensión inicial enumera matrices individuales, en pares gate/up por experto.
        total = c.num_experts + int(c.v3 and not c.v5)
        self.routed_dropout = 0.0
        if c.relu2_experts:
            self.shared_up = nn.Parameter(torch.empty(1, c.shared_size, d))
            self.shared_down = nn.Parameter(torch.empty(1, d, c.shared_size))
        elif c.v5:
            self.shared_gu = nn.Parameter(torch.empty(2, c.shared_size, d))
            self.shared_down = nn.Parameter(torch.empty(1, d, c.shared_size))
        if c.v3:
            self.shared_gate = nn.Linear(d, 1, False)
            self.register_buffer("_weighted_counts", torch.zeros(c.num_experts), persistent=False)
        if c.relu2_experts:
            self.w_up = nn.Parameter(torch.empty(c.num_experts, c.expert_size, d))
        elif c.packed_experts:
            self.w_gate_up = nn.Parameter(torch.empty(2 * total, c.expert_size, d))
        else:
            self.w_up = nn.Parameter(torch.empty(c.num_experts, c.expert_size, d))
            self.w_gate = nn.Parameter(torch.empty_like(self.w_up))
        self.w_down = nn.Parameter(torch.empty(total, d, c.expert_size))
        self.register_buffer("router_bias", torch.zeros(c.num_experts))
        self.register_buffer("_load_counts", torch.zeros(c.num_experts), persistent=False)

    def route(self, z):
        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            inputs = z.float()
            if hasattr(self, "router_center"):
                # El lote actual solo contribuye al centro del paso siguiente.
                if self.training and torch.is_grad_enabled():
                    self._input_sum.add_(inputs.detach().sum(0))
                inputs = inputs - self.router_center.float()
            if self.norm_router:
                # Normalizar tras Canon evita cambios de escala entre inicio y mitad de documento.
                inputs = norm(inputs)
            logits = F.linear(inputs, self.router.weight.float())
            idx = (logits + self.router_bias.float()).topk(self.top_k, dim=-1).indices
            selected = logits.gather(-1, idx)
            weights = (F.logsigmoid(selected) if self.sigmoid_mix else selected).softmax(-1)
            return idx, weights, logits

    def forward(self, z, aux_losses=None, row_weights=None, previous_load=None):
        x = z.flatten(0, 1)
        idx, weights, logits = self.route(x)
        flat = idx.flatten()
        # bincount de tamaño fijo en CUDA: torch.bincount sincroniza para averiguar el máximo.
        if flat.is_cuda:
            counts = flat.new_zeros(self.num_experts).scatter_add_(0, flat, torch.ones_like(flat))
        else:
            counts = torch.bincount(flat, minlength=self.num_experts)
        balance = counts
        if row_weights is not None:
            weights_per_route = row_weights[:, None, None].expand(-1, z.size(1), self.top_k)
            balance = row_weights.new_zeros(self.num_experts).scatter_add_(0, flat, weights_per_route.reshape(-1))
        if self.training and torch.is_grad_enabled():
            self._load_counts.add_(counts)
            if hasattr(self, "_weighted_counts"):
                self._weighted_counts.add_(balance)
        if aux_losses is not None:
            with torch.amp.autocast(device_type=z.device.type, enabled=False):
                probs = logits.softmax(dim=-1)
                if row_weights is not None:
                    probs = probs.view(*z.shape[:2], -1).mean(1)
                    probs = (probs * row_weights[:, None]).sum(0) / row_weights.sum()
                else:
                    probs = probs.mean(dim=0)
                if previous_load is None:
                    frac = balance.float() / balance.sum()
                    aux_losses.append(self.num_experts * (frac * probs).sum())
                else:
                    # Carga relativa global del paso anterior ya cerrado, fija para todos los microlotes.
                    aux_losses.append((previous_load * probs).sum())

        _, order = (flat.to(torch.int32) if flat.is_cuda else flat).sort()
        tokens = order // self.top_k
        rows = x.index_select(0, tokens)
        if self.training and self.training_mm is not None and rows.dtype == torch.bfloat16:
            y = grouped_experts_relu2(rows, counts, self.w_up, self.w_down, self.training_mm)
        elif self.relu2:
            y = dispatch_relu2(rows, counts, self.w_up, self.w_down, grouped=self.grouped)
        elif hasattr(self, "shared_gu"):
            shared_gu, shared_down = self.shared_gu, self.shared_down
            y = dispatch_packed(rows, counts, self.w_gate_up, self.w_down, grouped=self.grouped)
        elif hasattr(self, "shared_gate"):
            gu, shared_gu = self.w_gate_up.split((2 * self.num_experts, 2))
            down, shared_down = self.w_down.split((self.num_experts, 1))
            y = dispatch_packed(rows, counts, gu, down, grouped=self.grouped)
        elif hasattr(self, "w_gate_up"):
            y = dispatch_packed(rows, counts, self.w_gate_up, self.w_down)
        else:
            y = dispatch_experts(rows, counts, self.w_up, self.w_gate, self.w_down)
        w = weights.flatten().index_select(0, order)
        if self.relu2 or hasattr(self, "shared_gu"):
            # Sumar las rutas en FP32 antes de volver al tipo del residual.
            routed = torch.zeros_like(x, dtype=torch.float32).index_add_(0, tokens, y.float() * w[:, None])
            routed = F.dropout(routed.to(x.dtype), self.routed_dropout, self.training)
        else:
            routed = torch.zeros_like(x).index_add_(0, tokens, (y * w.to(y.dtype)[:, None]).to(x.dtype))
        if self.relu2:
            shared = F.linear(F.relu(F.linear(x, self.shared_up[0])).square(), self.shared_down[0])
            shared = 2 * self.shared_gate(x).sigmoid() * shared
            if self.dual_residual:
                return (routed + shared).view_as(z), (routed - shared).view_as(z)
            routed = routed + shared
        elif hasattr(self, "shared_gate"):
            gate, up = F.linear(x, shared_gu.flatten(0, 1)).chunk(2, -1)
            shared = F.linear(F.silu(gate) * up, shared_down[0])
            gain = 2 if hasattr(self, "shared_gu") else 1
            routed = routed + gain * self.shared_gate(x).sigmoid() * shared
        return routed.view_as(z)


def document_offsets(ids, eos):
    """Inicio de cada fila o EOS, sin concatenar documentos ni cambiar su orden."""
    starts = ids.eq(eos)
    starts[:, 0] = True
    offsets = starts.flatten().nonzero().flatten().to(torch.int32)
    # Como en Iberia Marea (#325), los segmentos vacíos estabilizan la forma.
    # Se redondea hacia arriba y nunca se trunca una fila con muchos EOS.
    return F.pad(offsets, (0, 1 + (-len(offsets)) % 64), value=ids.numel())


def segmented_attention(q, k, v, offsets, window):
    from torch.nn.attention.varlen import varlen_attn

    b, heads, t, d = q.shape
    packed = [x.transpose(1, 2).reshape(b * t, x.size(1), d).contiguous() for x in (q, k, v)]
    # Ambos extremos son inclusivos. 128 posiciones = 127 anteriores y la actual.
    a = varlen_attn(*packed, offsets, offsets, t, t, window_size=(window - 1, 0),
                    enable_gqa=heads != k.size(1))
    return a.view(b, t, heads, d).transpose(1, 2)


def document_blocks(doc, window=0):
    """Una máscara por microlote, compartida entre capas y cabezas (global o ventana deslizante)."""
    from torch.nn.attention.flex_attention import create_block_mask

    b, t = doc.shape
    # El kernel puede consultar la tesela final completa de 128 posiciones.
    doc = F.pad(doc, (0, -t % 128), value=-1)

    if window:
        def same_doc(batch, head, query, key):
            return (query >= key) & ((query - key) < window) & (doc[batch, query] == doc[batch, key])
    else:
        def same_doc(batch, head, query, key):
            return (query >= key) & (doc[batch, query] == doc[batch, key])

    return create_block_mask(same_doc, b, 1, t, t, device=doc.device, BLOCK_SIZE=128)


@cache
def compiled_attention():
    from torch.nn.attention.flex_attention import flex_attention

    return torch.compile(flex_attention, dynamic=False, fullgraph=True)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c.hidden_size
        self.heads = c.num_attention_heads
        self.kv_heads = c.num_key_value_heads
        self.head_dim = c.head_dim
        self.kv_dim = self.kv_heads * self.head_dim
        self.q_dim = self.heads * self.head_dim
        self.q_proj = nn.Linear(d, self.q_dim, False)
        self.k_proj = nn.Linear(d, self.kv_dim, False)
        self.v_proj = nn.Linear(d, self.kv_dim, False)
        self.proj = nn.Linear(self.q_dim, d, False)
        self.resid_dropout = 0.0
        if c.v5:
            self.soft_xsa = nn.Parameter(torch.full((self.heads,), -2.0))
        if c.value_embeds:
            self.ve_gate = nn.Linear(d, self.kv_heads, False)
        self.input_norm = RMSNorm(d, eps=1e-6)
        self.q_norm = RMSNorm(c.head_dim, eps=1e-6)
        self.k_norm = RMSNorm(c.head_dim, eps=1e-6)
        self.post_norm = RMSNorm(d, eps=1e-6)
        self.moe = SparseMoE(c)
        self.ple_gate = nn.Linear(d, c.ple_dim, False)
        self.ple_proj = nn.Linear(c.ple_dim, d, False)
        if c.v3:
            self.head_gate = nn.Linear(d, self.heads, False)
            self.canon_taps = nn.Parameter(torch.zeros(2, 6 if c.v5 else 2, d))

    def attn_sublayer(self, x, ple, cos, sin, valid=None, first_v=None, mix=None, mask=None, ve=None):
        b, t, _ = x.shape
        z = self.input_norm(x).to(x.dtype)
        if valid is not None:
            z = canon(z, self.canon_taps[0], valid)
        q = self.q_proj(z).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(z).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(z).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        if ve is not None:
            v = v + (2 * self.ve_gate(z).sigmoid()).transpose(1, 2).unsqueeze(-1) * ve
        if mix is not None:
            v = torch.lerp(v, first_v, mix.sigmoid().to(v.dtype))
        original_v = v
        q = rotate(self.q_norm(q).to(v.dtype), cos, sin)
        k = rotate(self.k_norm(k).to(v.dtype), cos, sin)
        repeat = self.heads // self.kv_heads
        if isinstance(mask, tuple):
            a = segmented_attention(q, k, v, *mask)
        elif mask is not None and not isinstance(mask, torch.Tensor):
            if torch.compiler.is_compiling():
                from torch.nn.attention.flex_attention import flex_attention

                a = flex_attention(q, k, v, block_mask=mask, enable_gqa=repeat > 1)
            else:
                a = compiled_attention()(q, k, v, block_mask=mask, enable_gqa=repeat > 1)
        else:
            if (mask is not None or q.dtype == torch.float32) and repeat > 1:
                k, v = k.repeat_interleave(repeat, 1), v.repeat_interleave(repeat, 1)
            a = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=mask,
                is_causal=mask is None,
                enable_gqa=(k.size(1) != self.heads),
            )
        if hasattr(self, "soft_xsa"):
            u = F.normalize(original_v, dim=-1, eps=1e-6).unsqueeze(2)
            grouped = a.reshape(b, self.kv_heads, repeat, t, self.head_dim)
            projection = ((grouped * u).sum(-1, keepdim=True) * u).reshape_as(a)
            alpha = 1.5 * self.soft_xsa.sigmoid().to(a.dtype)
            a = a - alpha[None, :, None, None] * projection
        if valid is not None:
            a = a * (2 * self.head_gate(z).sigmoid()).transpose(1, 2).unsqueeze(-1)
        memory = self.ple_proj(F.silu(self.ple_gate(z)) * norm(ple))
        out = self.proj(a.transpose(1, 2).reshape(b, t, self.q_dim))
        x = x + F.dropout(out, self.resid_dropout, self.training) + memory
        z = self.post_norm(x).to(x.dtype)
        if valid is not None:
            z = canon(z, self.canon_taps[1], valid)
        return x, z, original_v

    def forward(
        self,
        x,
        ple,
        cos,
        sin,
        aux_losses,
        valid=None,
        row_weights=None,
        first_v=None,
        mix=None,
        mask=None,
        previous_load=None,
        ve=None,
    ):
        x, z, v = self.attn_sublayer(x, ple, cos, sin, valid, first_v, mix, mask, ve)
        output = self.moe(z, aux_losses, row_weights, previous_load)
        if self.moe.dual_residual:
            total, contrast = output
            return x + total, v, contrast
        return x + output, v


def rotate_streams(x, side, angle):
    """Rotación ortogonal por canal con parámetro de Cayley. Cero conserva el flujo principal."""
    u = 0.125 * angle.float().tanh()
    scale = (1 + u.square()).reciprocal()
    cos = ((1 - u.square()) * scale).to(x.dtype)
    sin = (2 * u * scale).to(x.dtype)
    return cos * x + sin * side, cos * side - sin * x


CE_CHUNK = 1024


def ce_and_log_z(logits, targets):
    scores = logits.float()
    ce = F.cross_entropy(scores, targets, reduction="none")
    return ce, ce + scores.gather(1, targets[:, None]).squeeze(1)


def chunked_ce(logits, targets):
    """Recalcular solo el softmax por bloques. La proyección de vocabulario se ejecuta una vez."""
    scores = logits.flatten(0, 1).split(CE_CHUNK)
    labels = targets.flatten().split(CE_CHUNK)
    chunks = [
        checkpoint(ce_and_log_z, s, y, use_reentrant=False, preserve_rng_state=False)
        for s, y in zip(scores, labels, strict=True)
    ]
    return tuple(torch.cat(values).view_as(targets) for values in zip(*chunks, strict=True))


class PrefixMemory(nn.Module):
    """Sucesores de contextos exactos de lotes cerrados, hasta ocho tokens en V5.4.

    Dos particiones por paridad de fila. Entrenando se lee solo la contraria,
    incluso en la segunda vuelta. No se escribe desde forward ni en evaluación.
    """

    def __init__(self, bits, width, eos, calibrated=False, extended=False):
        super().__init__()
        self.bits, self.eos = bits, eos
        self.calibrated = calibrated
        if extended and not calibrated:
            raise ValueError("Los prefijos largos necesitan calibración")
        self.extended = extended
        self.lengths = (2, 3, 4, 6, 8) if extended else (2, 3, 4) if calibrated else (2, 4)
        self.orders = len(self.lengths)
        # Cada banco termina con dos tablas para verificar los tokens anteriores
        # al sufijo de cuatro. Se guardan con los votos, fuera de la EMA.
        self.extra_offset = 2 << bits
        self.stride = (self.orders << bits) + (self.extra_offset if extended else 0)
        self.register_buffer("slots", torch.zeros(2 * self.stride, dtype=torch.long))
        self.context = nn.Linear(width, self.orders, bias=False)
        self.score = nn.Sequential(nn.Linear(10 if calibrated else 6, 32, False), nn.SiLU(), nn.Linear(32, 1, False))

    def addresses(self, ids):
        return self._keys(ids)[:3]

    def _keys(self, ids):
        # Código inyectivo de 56 bits. El índice y la etiqueta juntos recuperan
        # todo el código. Una colisión de índice solo puede causar un fallo.
        ids = ids.long()
        prev = F.pad(ids, (3, 0)).unfold(1, 4, 1)
        a, b, c, d = prev.unbind(-1)
        pair = (c << 14) | d
        triple = (b << 28) | pair
        quad = (a << 42) | triple
        pos = torch.arange(ids.size(1), device=ids.device)
        ok = (c != self.eos) & (d != self.eos) & (pos >= 1)
        ok3 = ok & (b != self.eos) & (pos >= 2)
        ok4 = ok3 & (a != self.eos) & (pos >= 3)
        keys = (pair, triple, quad) if self.calibrated else (pair, quad)
        valid = (ok, ok3, ok4) if self.calibrated else (ok, ok4)
        upper = None
        if self.extended:
            # Para un prefijo anterior fijo, XOR y la permutación de 56 bits
            # conservan el sufijo completo. Verificar también el prefijo evita
            # aceptar dos frases distintas que produzcan la misma clave.
            def earlier(x):
                return F.pad(x, (4, 0))[:, :ids.size(1)]

            six, eight = earlier(pair), earlier(quad)
            upper = torch.stack((six, eight), -1)
            # Mezclar antes del XOR para dispersar también repeticiones ABCD ABCD.
            keys += (quad ^ ((six * 1000003) & ((1 << 56) - 1)),
                     quad ^ ((eight * 1000003) & ((1 << 56) - 1)))
            valid += (ok4 & earlier(ok), ok4 & earlier(ok4))
        keys = torch.stack(keys, -1)
        keys = ((keys ^ (keys >> 27)) * 15485863) & ((1 << 56) - 1)
        keys = keys ^ (keys >> 25)
        valid = torch.stack(valid, -1)
        index = (keys & ((1 << self.bits) - 1)) + (torch.arange(self.orders, device=ids.device) << self.bits)
        return index, keys >> self.bits, valid, upper

    @torch.no_grad()
    def observe(self, rows, start):
        """Última observación válida por celda y lote global, en orden de corpus."""
        if not self.training:
            raise RuntimeError("Memoria congelada durante la evaluación")
        index, tag, valid, upper = self._keys(rows[:, :-1])
        parity = (torch.arange(len(rows), device=rows.device) + start) % 2
        index = index + parity[:, None, None] * self.stride
        target = rows[:, 1:, None].long().expand_as(index)
        # Orden estable y una escritura por dirección también en CUDA.
        idx, order = index.masked_fill(~valid, -1).flatten().sort(stable=True)
        last = (idx >= 0) & (idx != F.pad(idx[1:], (0, 1), value=-1))
        idx, order = idx[last], order[last]
        tag, target = tag.flatten()[order], target.flatten()[order]
        old = self.slots[idx]
        hit = (old >> 26) == tag
        if self.extended:
            long = order % self.orders >= 3
            extra = idx[long] + self.extra_offset
            selected = order[long]
            prefix = upper.flatten(0, 1)[selected // self.orders, selected % self.orders - 3]
            hit[long] = hit[long] & (self.slots[extra] == prefix)
            self.slots[extra] = prefix
        # Voto mayoritario cancelable y nº de lotes, ambos saturados a 63.
        votes = ((old >> 14) & 63) * hit
        seen = ((old >> 20) & 63) * hit
        candidate = torch.where(votes == 0, target, old & 16383)
        votes = torch.where(candidate == target, votes + 1, votes - 1).clamp_max(63)
        if self.calibrated:
            # Empate: conservar el último sucesor con confianza cero como señal para la red.
            candidate = torch.where(votes == 0, target, candidate)
        self.slots[idx] = (tag << 26) | ((seen + 1).clamp_max(63) << 20) | (votes << 14) | candidate

    def lookup(self, ids, parity=None):
        idx, tag, valid, upper = self._keys(ids)
        if parity is None:
            banks = torch.arange(2, device=ids.device)
        else:
            banks = (1 - parity.long()).view(-1, 1, 1, 1)
        addresses = idx.unsqueeze(-1) + banks * self.stride
        stored = self.slots[addresses]
        votes = ((stored >> 14) & 63).float()
        seen = ((stored >> 20) & 63).float()
        available = seen > 0 if self.calibrated else votes > 0
        hit = valid.unsqueeze(-1) & ((stored >> 26) == tag.unsqueeze(-1)) & available
        if self.extended:
            hit[..., 3:, :] &= self.slots[addresses[..., 3:, :] + self.extra_offset] == upper.unsqueeze(-1)
        return stored & 16383, votes, seen, hit

    def forward(self, logits, hidden, ids, parity):
        candidate, votes, seen, hit = self.lookup(ids, parity)
        indices = candidate.flatten(-2)
        base = logits.detach().gather(-1, indices).float().view_as(votes)
        context = self.context(hidden).float().unsqueeze(-1).expand_as(votes)
        if self.calibrated:
            features = self.evidence(logits, ids, candidate, votes, seen, hit, base, context)
            raw = self.score(features).squeeze(-1).float()
            delta = self.combine(raw, hit)
            return logits.scatter_add_(-1, indices, delta.flatten(-2).to(logits.dtype))
        features = torch.stack((
            torch.ones_like(base), seen.log1p(), votes.log1p(),
            votes / seen.clamp_min(1), base * 0.1, context,
        ), -1)
        # Una corrección acotada por orden. La media de los dos bancos evita
        # duplicar el refuerzo si ambos predicen el mismo sucesor en evaluación.
        delta = 4 * self.score(features).squeeze(-1).float().tanh() * hit / hit.size(-1)
        return logits.scatter_add_(-1, indices, delta.flatten(-2).to(logits.dtype))

    def evidence(self, logits, ids, candidate, votes, seen, hit, base, context):
        # Certeza relativa al máximo de la red. Invariante a desplazar todos los logits.
        best = logits.detach().amax(-1).float()[:, :, None, None]
        relative = ((base - best) * 0.1).clamp_min(-5)
        order = torch.arange(self.orders, device=ids.device, dtype=torch.float32).view(1, 1, -1, 1)
        agree = candidate.unsqueeze(3).eq(candidate.unsqueeze(2)) & hit.unsqueeze(2)
        consensus = (agree.sum(3).float() - 1) / (self.orders - 1)
        # Aciertos de la misma tabla ya revelados en el documento, nunca del objetivo actual.
        prev = (candidate[:, :-1] == ids[:, 1:, None, None]) & hit[:, :-1]
        prev &= ids[:, 1:, None, None] != self.eos
        streak = F.pad(prev, (0, 0, 0, 0, 1, 0))
        length = streak.float()
        for _ in range(3):
            streak = streak & F.pad(streak[:, :-1], (0, 0, 0, 0, 1, 0))
            length = length + streak.float()
        return torch.stack((
            torch.ones_like(base), order.expand_as(base), seen.log1p(), votes.log1p(),
            votes / (seen + 1), relative, (relative == 0).float(), consensus, length * 0.25, context,
        ), -1)

    @staticmethod
    def combine(raw, hit):
        # Promedio por orden solo entre bancos disponibles. Acotar la suma de
        # los cambios por posición aunque varios órdenes propongan el mismo ID.
        weighted = raw.tanh() * hit / hit.sum(-1, keepdim=True).clamp_min(1)
        return 8 * weighted / weighted.abs().sum((-1, -2), keepdim=True).clamp_min(1)


class QwenMiniLM(PreTrainedModel):
    config_class = QwenMiniConfig
    _supports_sdpa = True

    def __init__(self, config):
        super().__init__(config)
        c, d = config, config.hidden_size
        self.tokens = nn.Embedding(c.vocab_size, d)
        self.ple = nn.Embedding(c.vocab_size, c.num_hidden_layers * c.ple_dim)
        banks = 8 if c.v4 else 6 if c.v3 else 4
        if c.v4:
            self.bank_gate = nn.Linear(d, banks, False)
        halves = 2 if c.v51 else 1
        self.lexical = nn.Embedding(banks * halves * c.buckets, c.memory_dim // halves)
        if c.v51:
            self.lex_layers = (
                tuple(sorted({0, *(round(c.num_hidden_layers * p / 4) for p in (1, 2, 3))}))
                if c.num_hidden_layers >= 8
                else (0, c.num_hidden_layers // 2)
            )
            self.lex_gates = nn.ModuleList(nn.Linear(d, banks * c.memory_dim, False) for _ in self.lex_layers)
            self.lex_projs = nn.ModuleList(nn.Linear(banks * c.memory_dim, d, False) for _ in self.lex_layers)
        else:
            self.lexproj = nn.Linear(banks * c.memory_dim, d, False)
            self.lexgate = nn.Linear(d, 1, False)
        if c.rosa:
            self.rosa_layers = (0, c.num_hidden_layers // 2)
            self.rosa_embed = nn.Embedding(c.vocab_size, 128)
            self.rosa_len = nn.Embedding(ROSA_MAX + 1, 128)
            self.rosa_dist = nn.Embedding(16, 128)
            self.rosa_gates = nn.ModuleList(nn.Linear(d, 128, False) for _ in self.rosa_layers)
            self.rosa_projs = nn.ModuleList(nn.Linear(128, d, False) for _ in self.rosa_layers)
        if c.value_embeds:
            self.n_ve = min(6, c.num_hidden_layers)
            self.value_embeds = nn.Embedding(c.vocab_size, self.n_ve * c.num_key_value_heads * c.head_dim)
        if c.x0_residual:
            self.x0_lambdas = nn.Parameter(torch.tensor([[1.0, 0.0]] * c.num_hidden_layers))
        if c.v3:
            self.register_buffer("forms", torch.arange(c.vocab_size)[:, None].repeat(1, 4 if c.v51 else 2))
            if not c.v51:
                self.lexmid = nn.Linear(banks * c.memory_dim, d, False)
                self.mid_gate = nn.Linear(d, banks * c.memory_dim if c.v5 else 1, False)
            self.skips = nn.ParameterList(nn.Parameter(torch.zeros(d)) for _ in range(c.num_hidden_layers // 2))
            orders = len(COPY_ORDERS) + int(c.v4)
            self.suffix_gate = nn.Linear(d, 1 + orders if c.v31 else 4, False)
            if c.v31:
                if c.v4:
                    conf_in = 5 * orders + 2 + (orders if c.v51 else 0)
                    self.confidence = nn.Sequential(
                        nn.Linear(conf_in, 64, False),
                        nn.SiLU(),
                        nn.Linear(64, 2 + orders, False),
                    )
                else:
                    self.confidence = nn.Linear(5 * orders, 2 + orders, False)
                self.value_mix = nn.Parameter(torch.full((c.num_hidden_layers - 1 - int(c.v5),), -2.0))
        self.layers = nn.ModuleList(Block(c) for _ in range(c.num_hidden_layers))
        if c.dual_residual:
            self.stream_angles = nn.Parameter(torch.zeros(c.num_hidden_layers, d))
        if c.v41 or c.v51:
            first = self.layers[0].moe
            first.register_buffer("router_center", torch.zeros(d))
            first.register_buffer("_input_sum", torch.zeros(d), persistent=False)
        if c.v41:
            self.register_buffer("expert_load_ema", torch.ones(c.num_hidden_layers, c.num_experts))
        self.final_norm = RMSNorm(d, eps=1e-6)
        self.head = nn.Linear(d, c.vocab_size, False)
        if c.depth_readout:
            # Tres estados del tronco, con coeficientes separados para vocabulario y copia.
            self.depth_layers = tuple(round(c.num_hidden_layers * p / 6) for p in (1, 3, 5))
            self.depth_gate = nn.Parameter(torch.zeros(6, d))
        ptr_total = c.pointer_heads * c.pointer_dim
        self.pointer = nn.Linear(d, 3 * ptr_total, False)
        if c.v5:
            self.distance_bias = nn.Parameter(torch.zeros(c.pointer_heads, 16))
            bias_orders = len(COPY_ORDERS) + 1 if c.v51 else 2
            self.suffix_bias = nn.Parameter(torch.zeros(bias_orders, c.pointer_heads, 1, 1))
            self.register_buffer("router_load", torch.ones(c.num_hidden_layers, c.num_experts))
        if c.v51:
            self.register_buffer("last_router_load", torch.ones(c.num_hidden_layers, c.num_experts))
        self.lex_dropout = c.lex_dropout
        self.pointer_temp = nn.Parameter(torch.full((c.pointer_heads, 1, 1), 1.65))
        self.pointer_mix = nn.Linear(d, c.pointer_heads, False)
        self.gate = nn.Linear(d, 1, False)
        if c.prefix_bits:
            self.prefix = PrefixMemory(c.prefix_bits, d, c.eos_token_id, c.calibrated_prefix,
                                       extended=c.v54 and c.calibrated_prefix)
        if c.boundary_prior:
            self.register_buffer("forbidden", torch.zeros(c.vocab_size, (c.vocab_size + 7) // 8, dtype=torch.uint8))
        self.post_init()
        if c.prefix_bits:
            nn.init.zeros_(self.prefix.score[-1].weight)
        res_std = 0.02 / (2 * c.num_hidden_layers) ** 0.5
        for layer in self.layers:
            nn.init.normal_(layer.proj.weight, std=res_std)
            if c.v51:
                nn.init.normal_(layer.ple_proj.weight, std=res_std)
            if c.relu2_experts:
                nn.init.normal_(layer.moe.w_up, std=0.02)
                nn.init.normal_(layer.moe.w_down, std=res_std)
                nn.init.normal_(layer.moe.shared_up, std=0.02)
                nn.init.normal_(layer.moe.shared_down, std=res_std)
            else:
                if c.packed_experts:
                    nn.init.normal_(layer.moe.w_gate_up, std=0.02)
                else:
                    nn.init.normal_(layer.moe.w_gate, std=0.02)
                    nn.init.normal_(layer.moe.w_up, std=0.02)
                nn.init.normal_(layer.moe.w_down, std=res_std)
                if c.v5:
                    nn.init.normal_(layer.moe.shared_gu, std=0.02)
                    nn.init.normal_(layer.moe.shared_down, std=res_std)
            nn.init.normal_(layer.moe.router.weight, std=0.02)
            if c.value_embeds:
                nn.init.zeros_(layer.ve_gate.weight)
        if c.v51:
            # Inicializar tablas a cero: n-gramas no vistos en evaluación aportan 0 exacto sin ruido.
            nn.init.zeros_(self.lexical.weight)
            for proj in self.lex_projs:
                nn.init.normal_(proj.weight, std=res_std)
        if c.rosa:
            nn.init.zeros_(self.rosa_embed.weight)
            nn.init.zeros_(self.rosa_len.weight)
            nn.init.zeros_(self.rosa_dist.weight)
            for proj in self.rosa_projs:
                nn.init.normal_(proj.weight, std=res_std)
        if c.value_embeds:
            nn.init.zeros_(self.value_embeds.weight)
        if c.v3:
            if not c.v5:
                nn.init.zeros_(self.mid_gate.weight)
            nn.init.zeros_(self.suffix_gate.weight)
            if c.v4:
                nn.init.zeros_(self.bank_gate.weight)
                nn.init.zeros_(self.confidence[-1].weight)
            elif c.v31:
                nn.init.zeros_(self.confidence.weight)
            for layer in self.layers:
                nn.init.zeros_(layer.head_gate.weight)
                nn.init.zeros_(layer.moe.shared_gate.weight)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.pointer_mix.weight)
        if not c.v51:
            nn.init.zeros_(self.lexgate.weight)
        nn.init.normal_(self.head.weight, std=0.007)

    def _init_weights(self, module):
        if isinstance(module, (nn.Embedding, nn.Linear)):
            nn.init.normal_(module.weight, std=0.02)

    def get_input_embeddings(self):
        return self.tokens

    def get_output_embeddings(self):
        return self.head

    @torch.no_grad()
    def update_router_bias(self, gamma=0.01, *, log=False):
        """Ajusta el sesgo con los recuentos del paso completo, sumados entre réplicas."""
        counts = torch.stack([layer.moe._load_counts for layer in self.layers])
        balance = counts
        if self.config.v3:
            balance = torch.stack([layer.moe._weighted_counts for layer in self.layers])
        if self.config.v41 or self.config.v51:
            first = self.layers[0].moe
            tokens = counts[0].sum() // self.config.top_k
            first.router_center.lerp_(first._input_sum / tokens.clamp_min(1), (tokens > 0).float() * 0.02)
            first._input_sum.zero_()
        if self.config.v41:
            mean = counts.float().mean(-1, keepdim=True)
            self.expert_load_ema.lerp_(counts / mean.clamp_min(1e-12), (mean > 0).float() * 0.05)
        if self.config.v5 and (gamma or self.config.v51):
            # En V5.1 el auxiliar usa la carga exacta del último paso global (sin retardo EMA).
            mean = balance.mean(-1, keepdim=True)
            rel = balance / mean.clamp_min(1e-12)
            if self.config.v51:
                self.last_router_load.copy_(torch.where(mean > 0, rel, self.last_router_load))
            self.router_load.lerp_(rel, (mean > 0).float() * 0.12)
        if gamma:
            if self.config.v5:
                changes = (1 - self.router_load).clamp(-2, 1)
                changes = (changes - changes.mean(-1, keepdim=True)) * (mean > 0)
            elif self.config.integral_router:
                changes = router_error(counts, balance)
                if self.config.v41:
                    # Ganancia acotada por capa, menor cerca del equilibrio.
                    rms = changes.square().mean(-1, keepdim=True).sqrt()
                    changes.mul_((0.5 + 2 * rms).clamp_max_(1.5))
            else:
                changes = (balance.mean(dim=1, keepdim=True) - balance).sign()
        for i, layer in enumerate(self.layers):
            if gamma:
                layer.moe.router_bias.add_(changes[i], alpha=gamma)
            layer.moe._load_counts.zero_()
            if self.config.v3:
                layer.moe._weighted_counts.zero_()
        if not log:
            return None
        counts = counts.cpu()
        loads = counts / counts.mean(dim=1, keepdim=True).clamp_min(1e-12)
        diagnostics = {}
        if self.config.v31 or self.config.integral_router:
            weighted = balance.cpu()
            weighted = weighted / weighted.mean(-1, keepdim=True).clamp_min(1e-12)
            diagnostics = {
                "max_media_por_capa": loads.amax(-1).tolist(),
                "cv_por_capa": loads.std(-1, correction=0).tolist(),
                "max_media_ponderada_por_capa": weighted.amax(-1).tolist(),
            }
        return {
            **diagnostics,
            "carga_min": round(loads.min().item(), 3),
            "carga_max": round(loads.max().item(), 3),
            "activos_por_capa": counts.count_nonzero(dim=1).tolist(),
            "asignaciones_por_capa": counts.int().tolist(),
        }

    def distributions(self, ids, aux_losses=None, row_weights=None, row_parity=None):
        b, t = ids.shape
        c = self.config
        if not 1 <= t <= c.max_position_embeddings:
            raise ValueError("Ventana fuera de 1..1000")
        pos, cos_f, sin_f, bucket, recency_cached = _position_cache(
            t, c.head_dim, c.rope_theta, c.max_position_embeddings, ids.device
        )
        doc = ids.eq(c.eos_token_id).cumsum(-1)
        allowed = (doc[:, :, None] == doc[:, None, :]).tril().unsqueeze(1)
        mask = local_mask = None
        if c.v5:
            if self.training and ids.is_cuda:
                if getattr(self, "segmented_training", False):
                    offsets = document_offsets(ids, c.eos_token_id)
                    mask, local_mask = (offsets, 0), (offsets, c.swa_window)
                else:
                    mask = document_blocks(doc)
                    if c.swa_window:
                        local_mask = document_blocks(doc, c.swa_window)
            else:
                mask = allowed
                if c.swa_window:
                    local_mask = allowed & ((pos[:, None] - pos[None, :]) < c.swa_window)[None, None]
        x = self.tokens(ids)
        if torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
        x = norm(x)
        x0 = x
        ple = self.ple(ids).to(x.dtype).split(c.ple_dim, dim=-1)
        ve_tables = None
        if c.value_embeds:
            ve_tables = (
                self.value_embeds(ids)
                .to(x.dtype)
                .view(b, t, self.n_ve, c.num_key_value_heads, c.head_dim)
                .permute(2, 0, 3, 1, 4)
            )
        cos, sin = cos_f.to(x.dtype), sin_f.to(x.dtype)
        valid = None
        canonical = self.forms[ids, 0] if c.v4 else None
        masks = rosa_feat = None
        if c.v5 and c.rosa:
            rosa_fn = compiled_suffix_and_rosa() if (self.training and ids.is_cuda) else suffix_and_rosa
            masks, (r_tok, r_len, r_dist, r_hit) = rosa_fn(
                ids,
                allowed.squeeze(1),
                c.eos_token_id,
                canonical,
                rosa=True,
                max_pos=c.max_position_embeddings,
            )
            rosa_feat = (
                self.rosa_embed(r_tok) + self.rosa_len(r_len) + self.rosa_dist(r_dist)
            ).to(x.dtype) * r_hit.to(x.dtype).unsqueeze(-1)
        if c.v3:
            valid = ids.ne(c.eos_token_id).unsqueeze(-1)
            keys = lexical_v3(
                ids,
                c.eos_token_id,
                c.buckets,
                self.forms,
                extended=c.v4,
                ending_pair=c.v5,
                paired=c.v51,
            )
            banks = self.lexical(keys).to(x.dtype)
            if c.v51:
                # Suma + producto bilineal de las dos mitades: 0 en no vistos, desambigua colisiones.
                h0, h1 = banks.reshape(b, t, 8, 2, c.memory_dim // 2).unbind(-2)
                banks = torch.cat((h0 + h1, h0 * h1), dim=-1)
                banks = banks * (2 * self.bank_gate(x).sigmoid()).unsqueeze(-1)
                memory = F.dropout(banks.flatten(-2), self.lex_dropout, self.training)
            else:
                if c.v4:
                    banks = norm(banks) * (2 * self.bank_gate(x).sigmoid()).unsqueeze(-1)
                memory = norm(banks.flatten(-2))
                memory = F.dropout(memory, self.lex_dropout, self.training)
            skips = []
            middle = len(self.layers) // 2
        lex_pos = {idx: k for k, idx in enumerate(self.lex_layers)} if c.v51 else {}
        rosa_pos = {idx: k for k, idx in enumerate(self.rosa_layers)} if c.rosa else {}
        first_v = None
        snapshots = []
        n_layers = len(self.layers)
        side = torch.zeros_like(x) if c.dual_residual else None
        for i, layer in enumerate(self.layers):
            if c.x0_residual:
                lam = self.x0_lambdas[i].to(x.dtype)
                x = lam[0] * x + lam[1] * x0
            if c.v51:
                if i in lex_pos:
                    k_lex = lex_pos[i]
                    x = x + self.lex_projs[k_lex](F.silu(self.lex_gates[k_lex](norm(x))) * memory)
                if i in rosa_pos:
                    k_rosa = rosa_pos[i]
                    x = x + self.rosa_projs[k_rosa](F.silu(self.rosa_gates[k_rosa](norm(x))) * rosa_feat)
                if i < middle:
                    skips.append(x)
                else:
                    x = x + self.skips[i - middle].to(x.dtype) * skips.pop()
            elif c.v3:
                if i == 0:
                    x = x + norm(self.lexproj(memory)) * (self.lexgate(x) - 1.5).sigmoid()
                if c.v5 and i < middle:
                    skips.append(x)
                if i == middle and c.v5:
                    x = x + self.lexmid(F.silu(self.mid_gate(norm(x))) * norm(memory))
                elif i == middle:
                    x = x + norm(self.lexmid(memory)) * (self.mid_gate(x) - 1.5).sigmoid()
                if i >= middle:
                    x = x + self.skips[i - middle].to(x.dtype) * skips.pop()
            elif i == 1:
                keys = lexical_ids(ids, c.eos_token_id, c.buckets)
                memory = self.lexical(keys).to(x.dtype).flatten(-2)
                extra = norm(self.lexproj(norm(memory)))
                x = x + extra * (self.lexgate(x) - 1.5).sigmoid()
            anchor = i == 0 or (c.v5 and i == middle)
            mix = self.value_mix[i - 1 - int(c.v5 and i > middle)] if c.v31 and not anchor else None
            load = self.last_router_load[i] if c.v51 and aux_losses is not None else None
            is_global = not c.swa_window or (i + 1) % 3 == 0 or i == n_layers - 1
            layer_mask = mask if is_global else local_mask
            layer_ve = ve_tables[i % self.n_ve] if ve_tables is not None else None
            outputs = layer(
                x,
                ple[i],
                cos,
                sin,
                aux_losses,
                valid,
                row_weights,
                first_v,
                mix,
                layer_mask,
                load,
                layer_ve,
            )
            if c.dual_residual:
                x, v, contrast = outputs
                x, side = rotate_streams(x, side + contrast, self.stream_angles[i])
            else:
                x, v = outputs
            if c.depth_readout and i + 1 in self.depth_layers:
                snapshots.append(x)
            if c.v31 and anchor:
                first_v = v
            if c.v3 and not c.v5 and i < middle:
                skips.append(x)
        x = self.final_norm(x).to(x.dtype)
        vocab_x = x
        if c.depth_readout:
            gates = 0.25 * F.linear(x, self.depth_gate).tanh()
            for j, state in enumerate(snapshots):
                feature = norm(state)
                vocab_x = vocab_x + gates[..., j : j + 1] * feature
                x = x + gates[..., j + 3 : j + 4] * feature

        # Puntero causal multicabeza sobre el documento actual
        hp, dp = self.config.pointer_heads, self.config.pointer_dim
        q, before, current = self.pointer(x).chunk(3, -1)
        key = current + F.pad(before[:, :-1], (0, 0, 1, 0)) * ids.ne(c.eos_token_id).unsqueeze(-1)
        q = q.view(b, t, hp, dp).transpose(1, 2)
        key = key.view(b, t, hp, dp).transpose(1, 2)
        score = (norm(q) @ norm(key).mT).float() * (dp**-0.5) * self.pointer_temp.float()
        recency = None
        if c.v5:
            score = score + self.distance_bias.float()[:, bucket]
            recency = recency_cached
            if masks is None:
                masks = suffix_masks(ids, allowed.squeeze(1), c.eos_token_id, canonical)
            if c.v51:
                for bias_k, m_k in zip(self.suffix_bias.float().unbind(), masks, strict=True):
                    score = score + bias_k * m_k[:, None]
            else:
                depth = sum(masks[:-1], start=torch.zeros_like(masks[0], dtype=torch.float32))
                exact, folded = self.suffix_bias.float().unbind()
                score = score + exact * depth[:, None] + folded * masks[-1][:, None]
        copy_heads = score.masked_fill(~allowed, -torch.inf).softmax(-1)
        mix = self.pointer_mix(x).float().softmax(-1)
        copy = (copy_heads * mix.transpose(1, 2).unsqueeze(-1)).sum(dim=1)
        gate = self.gate(x).squeeze(-1).float() - 2.0
        if c.v31:
            copy, delta = adaptive_copy(
                ids,
                allowed.squeeze(1),
                copy,
                self.suffix_gate(x),
                c.eos_token_id,
                self.confidence,
                c.vocab_size,
                canonical,
                recency,
                masks,
                raw_inputs=c.v51,
            )
            gate = gate + delta
        elif c.v3:
            copy = suffix_copy(ids, allowed.squeeze(1), copy, self.suffix_gate(x), c.eos_token_id)
        logits = self.head(vocab_x)
        if c.prefix_bits:
            if self.training and row_parity is None:
                raise ValueError("Falta la paridad de las filas para la memoria de entrenamiento")
            logits = self.prefix(logits, vocab_x, ids, row_parity)
        return logits, copy, gate

    def probabilities(self, ids, logits, copy, gate):
        prob = logits.float().softmax(-1) * (-gate).sigmoid().unsqueeze(-1)
        prob.scatter_add_(-1, ids[:, None, :].expand_as(copy), copy * gate.sigmoid().unsqueeze(-1))
        if self.config.boundary_prior and not self.training:
            # Ajuste fijo sobre la mezcla completa. Mantener soporte positivo
            # incluso si la entrada proviene de una tokenización no canónica.
            bits = self.forbidden[ids].unsqueeze(-1)
            shifts = torch.arange(8, device=ids.device, dtype=torch.uint8)
            mask = ((bits >> shifts) & 1).flatten(-2)[..., :prob.size(-1)].bool()
            prob = torch.where(mask, prob * math.exp(-7), prob)
            prob = prob / prob.sum(-1, keepdim=True)
        return prob

    def objective(
        self,
        ids,
        y,
        return_aux=False,
        row_weights=None,
        weight_mean=None,
        return_z=False,
        return_rows=False,
        loss_weights=None,
        row_parity=None,
    ):
        aux_losses = [] if return_aux and self.training else None
        logits, copy, gate = self.distributions(ids, aux_losses, row_weights, row_parity)
        if self.config.v51 and return_z:
            ce, z = chunked_ce(logits, y)
        else:
            ce = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten(), reduction="none").view_as(y)
            if return_z:
                z = ce + logits.gather(-1, y.unsqueeze(-1)).squeeze(-1).float()
        if self.config.boundary_prior and not self.training:
            prob = self.probabilities(ids, logits, copy, gate)
            nll = -prob.gather(-1, y.unsqueeze(-1)).squeeze(-1).clamp_min(1e-38).log()
        else:
            match = (copy * (ids[:, None, :] == y[:, :, None])).sum(-1)
            nll = -torch.logaddexp(F.logsigmoid(-gate) - ce, F.logsigmoid(gate) + match.clamp_min(1e-30).log())
        if return_rows:
            if not return_z:
                raise ValueError("El diagnóstico por fila requiere return_z")
            raw_rows = nll.detach().mean(dim=1)
        if self.config.v31 and self.training and (loss_weights is not None or row_weights is not None):
            weights = loss_weights.float() if loss_weights is not None else row_weights.float().sqrt()
            nll = nll * (weights / (weights.mean() if weight_mean is None else weight_mean))[:, None]
        nll = nll.mean()
        if return_z:
            aux = torch.stack(aux_losses).mean() if aux_losses else nll.new_zeros(())
            terms = (nll, aux, z.square().mean())
            return (*terms, raw_rows) if return_rows else terms
        if return_aux:
            return nll, torch.stack(aux_losses).mean() if aux_losses else nll.new_zeros(())
        return nll

    def forward(
        self,
        input_ids,
        attention_mask=None,
        labels=None,
        targets=None,
        return_aux=False,
        row_weights=None,
        weight_mean=None,
        return_z=False,
        return_rows=False,
        loss_weights=None,
        row_parity=None,
        **kwargs,
    ):
        if targets is not None:
            return self.objective(
                input_ids,
                targets,
                return_aux,
                row_weights,
                weight_mean,
                return_z,
                return_rows,
                loss_weights,
                row_parity,
            )
        if attention_mask is not None and not attention_mask[:, 0].all():
            raise ValueError("Se requiere relleno a la derecha")
        logits, copy, gate = self.distributions(input_ids)
        prob = self.probabilities(input_ids, logits, copy, gate)
        logp = prob.clamp_min(1e-38).log()
        loss = None if labels is None else F.nll_loss(logp[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
        return CausalLMOutput(loss=loss, logits=logp)


QwenMiniConfig.register_for_auto_class()
QwenMiniLM.register_for_auto_class("AutoModelForCausalLM")

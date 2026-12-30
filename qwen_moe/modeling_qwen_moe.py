"""MoE inspirado en Qwen3, con PLE, memoria de n-gramas y copia causal."""

import torch
import torch.nn.functional as F
from torch import nn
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
            "pointer_heads",
            "pointer_dim",
            "max_position_embeddings",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} debe ser un entero positivo")
        if self.v3 and (not self.packed_experts or self.num_hidden_layers % 2):
            raise ValueError("V3 requiere expertos empaquetados y un número par de capas")
        if not 0 <= self.lex_dropout < 1:
            raise ValueError("Probabilidad de descarte inválida")
        if self.num_hidden_layers < 2 or self.max_position_embeddings != 1000:
            raise ValueError("Se requieren al menos dos capas y ventana de 1.000")
        if type(self.aux_loss_coef) not in (int, float) or not 0 <= self.aux_loss_coef < float("inf"):
            raise ValueError("aux_loss_coef debe ser finito y no negativo")
        if self.top_k > self.num_experts:
            raise ValueError("top_k no puede superar num_experts")
        if self.hidden_size != self.num_attention_heads * self.head_dim or self.head_dim % 2:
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
    for a, b, c in ((64513, 92821, 0), (101111, 65537, 0), (7919, 104729, 131071), (524287, 196613, 99991)):
        code = (ids * a) ^ (prev * b) ^ (older * c)
        keys.append((code ^ (code >> 16)) % buckets + len(keys) * buckets)
    return torch.stack(keys, -1)


def lexical_v3(ids, eos, buckets, forms):
    """Seis bancos: 2g/3g, 2g/4g normalizados, salto de un token y terminación."""

    def lag(x):
        return F.pad(x[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)

    prev = lag(ids)
    older = lag(prev)
    canonical, ending = forms[ids].unbind(-1)
    left = lag(canonical)
    two = lag(left)
    three = lag(two)
    raw = (ids * 64513) ^ (prev * 92821)
    folded = (canonical * 7919) ^ (left * 104729)
    keys = (
        raw,
        raw ^ (older * 131071),
        folded,
        folded ^ (two * 65537) ^ (three * 99991),
        (ids * 524287) ^ (older * 196613),
        ending,
    )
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


def canon(x, taps, valid):
    """Convolución causal residual por canal con dos retardos y reinicio en EOS."""
    prev = F.pad(x[:, :-1], (0, 0, 1, 0)) * valid
    older = F.pad(prev[:, :-1], (0, 0, 1, 0)) * valid
    a, b = taps.to(x.dtype).unbind()
    return x + a * prev + b * older


def dispatch_experts(rows, counts, up, gate, down):
    """SwiGLU sin relleno ni descarte. Una lectura de tamaños por capa."""
    groups = zip(rows.split(counts.tolist()), up.unbind(), gate.unbind(), down.unbind())
    return torch.cat([F.linear(F.silu(F.linear(x, g)) * F.linear(x, u), d) for x, u, g, d in groups if len(x)])


def dispatch_packed(rows, counts, gate_up, down):
    """Dos proyecciones por experto. La vista no concatena pesos ni cambia los grupos de NorMuon."""
    weights = gate_up.view(len(down), -1, gate_up.size(-1))
    outputs = []
    for x, gu, d in zip(rows.split(counts.tolist()), weights.unbind(), down.unbind(), strict=True):
        if len(x):
            gate, up = F.linear(x, gu).chunk(2, dim=-1)
            outputs.append(F.linear(F.silu(gate) * up, d))
    return torch.cat(outputs)


class SparseMoE(nn.Module):
    """Solo expertos enrutados. El sesgo de carga afecta a la selección, no a la mezcla."""

    def __init__(self, c):
        super().__init__()
        d = c.hidden_size
        self.num_experts = c.num_experts
        self.top_k = c.top_k
        self.router = nn.Linear(d, c.num_experts, False)
        # La dimensión inicial enumera matrices individuales, en pares gate/up por experto.
        total = c.num_experts + int(c.v3)
        if c.v3:
            self.shared_gate = nn.Linear(d, 1, False)
            self.register_buffer("_weighted_counts", torch.zeros(c.num_experts), persistent=False)
        if c.packed_experts:
            self.w_gate_up = nn.Parameter(torch.empty(2 * total, c.expert_size, d))
        else:
            self.w_up = nn.Parameter(torch.empty(c.num_experts, c.expert_size, d))
            self.w_gate = nn.Parameter(torch.empty_like(self.w_up))
        self.w_down = nn.Parameter(torch.empty(total, d, c.expert_size))
        self.register_buffer("router_bias", torch.zeros(c.num_experts))
        self.register_buffer("_load_counts", torch.zeros(c.num_experts), persistent=False)

    def route(self, z):
        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            logits = F.linear(z.float(), self.router.weight.float())
            idx = (logits + self.router_bias.float()).topk(self.top_k, dim=-1).indices
            weights = logits.gather(-1, idx).softmax(-1)
            return idx, weights, logits

    def forward(self, z, aux_losses=None, row_weights=None):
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
                frac = balance.float() / balance.sum()
                aux_losses.append(self.num_experts * (frac * probs).sum())

        _, order = flat.sort()
        tokens = order // self.top_k
        rows = x.index_select(0, tokens)
        if hasattr(self, "shared_gate"):
            gu, shared_gu = self.w_gate_up.split((2 * self.num_experts, 2))
            down, shared_down = self.w_down.split((self.num_experts, 1))
            y = dispatch_packed(rows, counts, gu, down)
        elif hasattr(self, "w_gate_up"):
            y = dispatch_packed(rows, counts, self.w_gate_up, self.w_down)
        else:
            y = dispatch_experts(rows, counts, self.w_up, self.w_gate, self.w_down)
        w = weights.flatten().index_select(0, order).to(y.dtype)
        routed = torch.zeros_like(x).index_add_(0, tokens, (y * w[:, None]).to(x.dtype))
        if hasattr(self, "shared_gate"):
            gate, up = F.linear(x, shared_gu.flatten(0, 1)).chunk(2, -1)
            shared = F.linear(F.silu(gate) * up, shared_down[0])
            routed = routed + self.shared_gate(x).sigmoid() * shared
        return routed.view_as(z)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c.hidden_size
        self.heads = c.num_attention_heads
        self.kv_heads = c.num_key_value_heads
        self.head_dim = c.head_dim
        self.kv_dim = self.kv_heads * self.head_dim
        self.q_proj = nn.Linear(d, d, False)
        self.k_proj = nn.Linear(d, self.kv_dim, False)
        self.v_proj = nn.Linear(d, self.kv_dim, False)
        self.proj = nn.Linear(d, d, False)
        self.input_norm = RMSNorm(d, eps=1e-6)
        self.q_norm = RMSNorm(c.head_dim, eps=1e-6)
        self.k_norm = RMSNorm(c.head_dim, eps=1e-6)
        self.post_norm = RMSNorm(d, eps=1e-6)
        self.moe = SparseMoE(c)
        self.ple_gate = nn.Linear(d, c.ple_dim, False)
        self.ple_proj = nn.Linear(c.ple_dim, d, False)
        if c.v3:
            self.head_gate = nn.Linear(d, self.heads, False)
            self.canon_taps = nn.Parameter(torch.zeros(2, 2, d))

    def attn_sublayer(self, x, ple, cos, sin, valid=None):
        b, t, d = x.shape
        z = self.input_norm(x).to(x.dtype)
        if valid is not None:
            z = canon(z, self.canon_taps[0], valid)
        q = self.q_proj(z).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(z).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(z).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        q = rotate(self.q_norm(q).to(v.dtype), cos, sin)
        k = rotate(self.k_norm(k).to(v.dtype), cos, sin)
        if q.dtype == torch.float32 and self.kv_heads != self.heads:
            repeat = self.heads // self.kv_heads
            k, v = k.repeat_interleave(repeat, 1), v.repeat_interleave(repeat, 1)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(k.size(1) != self.heads))
        if valid is not None:
            a = a * (2 * self.head_gate(z).sigmoid()).transpose(1, 2).unsqueeze(-1)
        memory = self.ple_proj(F.silu(self.ple_gate(z)) * norm(ple))
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d)) + memory
        z = self.post_norm(x).to(x.dtype)
        if valid is not None:
            z = canon(z, self.canon_taps[1], valid)
        return x, z

    def forward(self, x, ple, cos, sin, aux_losses, valid=None, row_weights=None):
        x, z = self.attn_sublayer(x, ple, cos, sin, valid)
        return x + self.moe(z, aux_losses, row_weights)


class QwenMiniLM(PreTrainedModel):
    config_class = QwenMiniConfig
    _supports_sdpa = True

    def __init__(self, config):
        super().__init__(config)
        c, d = config, config.hidden_size
        self.tokens = nn.Embedding(c.vocab_size, d)
        self.ple = nn.Embedding(c.vocab_size, c.num_hidden_layers * c.ple_dim)
        banks = 6 if c.v3 else 4
        self.lexical = nn.Embedding(banks * c.buckets, c.memory_dim)
        self.lexproj = nn.Linear(banks * c.memory_dim, d, False)
        if c.v3:
            self.register_buffer("forms", torch.arange(c.vocab_size)[:, None].repeat(1, 2))
            self.lexmid = nn.Linear(banks * c.memory_dim, d, False)
            self.mid_gate = nn.Linear(d, 1, False)
            self.skips = nn.ParameterList(nn.Parameter(torch.zeros(d)) for _ in range(c.num_hidden_layers // 2))
            self.suffix_gate = nn.Linear(d, 4, False)
        self.lexgate = nn.Linear(d, 1, False)
        self.layers = nn.ModuleList(Block(c) for _ in range(c.num_hidden_layers))
        self.final_norm = RMSNorm(d, eps=1e-6)
        self.head = nn.Linear(d, c.vocab_size, False)
        ptr_total = c.pointer_heads * c.pointer_dim
        self.pointer = nn.Linear(d, 3 * ptr_total, False)
        self.pointer_temp = nn.Parameter(torch.full((c.pointer_heads, 1, 1), 1.65))
        self.pointer_mix = nn.Linear(d, c.pointer_heads, False)
        self.gate = nn.Linear(d, 1, False)
        self.post_init()
        res_std = 0.02 / (2 * c.num_hidden_layers) ** 0.5
        for layer in self.layers:
            nn.init.normal_(layer.proj.weight, std=res_std)
            if c.packed_experts:
                nn.init.normal_(layer.moe.w_gate_up, std=0.02)
            else:
                nn.init.normal_(layer.moe.w_gate, std=0.02)
                nn.init.normal_(layer.moe.w_up, std=0.02)
            nn.init.normal_(layer.moe.w_down, std=res_std)
            nn.init.normal_(layer.moe.router.weight, std=0.02)
        if c.v3:
            nn.init.zeros_(self.mid_gate.weight)
            nn.init.zeros_(self.suffix_gate.weight)
            for layer in self.layers:
                nn.init.zeros_(layer.head_gate.weight)
                nn.init.zeros_(layer.moe.shared_gate.weight)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.pointer_mix.weight)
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
        if gamma:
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
        return {
            "carga_min": round(loads.min().item(), 3),
            "carga_max": round(loads.max().item(), 3),
            "activos_por_capa": counts.count_nonzero(dim=1).tolist(),
            "asignaciones_por_capa": counts.int().tolist(),
        }

    def distributions(self, ids, aux_losses=None, row_weights=None):
        b, t = ids.shape
        c = self.config
        if not 1 <= t <= c.max_position_embeddings:
            raise ValueError("Ventana fuera de 1..1000")
        pos = torch.arange(t, device=ids.device)
        half = c.head_dim // 2
        phase = pos[:, None] * c.rope_theta ** (-torch.arange(half, device=ids.device) / half)
        x = self.tokens(ids)
        if torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
        x = norm(x)
        ple = self.ple(ids).to(x.dtype).split(c.ple_dim, dim=-1)
        cos, sin = phase.cos().to(x.dtype), phase.sin().to(x.dtype)
        valid = None
        if c.v3:
            valid = ids.ne(c.eos_token_id).unsqueeze(-1)
            keys = lexical_v3(ids, c.eos_token_id, c.buckets, self.forms)
            memory = norm(self.lexical(keys).to(x.dtype).flatten(-2))
            memory = F.dropout(memory, c.lex_dropout, self.training)
            skips = []
            middle = len(self.layers) // 2
        for i, layer in enumerate(self.layers):
            if c.v3:
                if i == 0:
                    x = x + norm(self.lexproj(memory)) * (self.lexgate(x) - 1.5).sigmoid()
                if i == middle:
                    x = x + norm(self.lexmid(memory)) * (self.mid_gate(x) - 1.5).sigmoid()
                if i >= middle:
                    x = x + self.skips[i - middle].to(x.dtype) * skips.pop()
            elif i == 1:
                keys = lexical_ids(ids, c.eos_token_id, c.buckets)
                memory = self.lexical(keys).to(x.dtype).flatten(-2)
                extra = norm(self.lexproj(norm(memory)))
                x = x + extra * (self.lexgate(x) - 1.5).sigmoid()
            x = layer(x, ple[i], cos, sin, aux_losses, valid, row_weights)
            if c.v3 and i < middle:
                skips.append(x)
        x = self.final_norm(x).to(x.dtype)

        # Puntero causal multicabeza sobre el documento actual
        hp, dp = self.config.pointer_heads, self.config.pointer_dim
        q, before, current = self.pointer(x).chunk(3, -1)
        key = current + F.pad(before[:, :-1], (0, 0, 1, 0)) * ids.ne(c.eos_token_id).unsqueeze(-1)
        q = q.view(b, t, hp, dp).transpose(1, 2)
        key = key.view(b, t, hp, dp).transpose(1, 2)
        score = (norm(q) @ norm(key).mT).float() * (dp**-0.5) * self.pointer_temp.float()
        doc = ids.eq(self.config.eos_token_id).cumsum(-1)
        allowed = (doc[:, :, None] == doc[:, None, :]).tril().unsqueeze(1)
        copy_heads = score.masked_fill(~allowed, -torch.inf).softmax(-1)
        mix = self.pointer_mix(x).float().softmax(-1)
        copy = (copy_heads * mix.transpose(1, 2).unsqueeze(-1)).sum(dim=1)
        if c.v3:
            copy = suffix_copy(ids, allowed.squeeze(1), copy, self.suffix_gate(x), c.eos_token_id)
        return self.head(x), copy, self.gate(x).squeeze(-1).float() - 2.0

    def objective(self, ids, y, return_aux=False, row_weights=None):
        aux_losses = [] if return_aux and self.training else None
        logits, copy, gate = self.distributions(ids, aux_losses, row_weights)
        ce = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten(), reduction="none").view_as(y)
        match = (copy * (ids[:, None, :] == y[:, :, None])).sum(-1)
        nll = -torch.logaddexp(F.logsigmoid(-gate) - ce, F.logsigmoid(gate) + match.clamp_min(1e-30).log()).mean()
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
        **kwargs,
    ):
        if targets is not None:
            return self.objective(input_ids, targets, return_aux, row_weights)
        if attention_mask is not None and not attention_mask[:, 0].all():
            raise ValueError("Se requiere relleno a la derecha")
        logits, copy, gate = self.distributions(input_ids)
        prob = logits.float().softmax(-1) * (-gate).sigmoid().unsqueeze(-1)
        prob.scatter_add_(-1, input_ids[:, None, :].expand_as(copy), copy * gate.sigmoid().unsqueeze(-1))
        logp = prob.clamp_min(1e-38).log()
        loss = None if labels is None else F.nll_loss(logp[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
        return CausalLMOutput(loss=loss, logits=logp)


QwenMiniConfig.register_for_auto_class()
QwenMiniLM.register_for_auto_class("AutoModelForCausalLM")

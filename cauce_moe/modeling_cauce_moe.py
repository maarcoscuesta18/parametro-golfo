"""Cauce-MoE: Transformer causal con GQA, MoE fino, Ve, saltos U-Net y puntero multicabeza."""
import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput


class CauceMoEConfig(PretrainedConfig):
    model_type = "cauce_moe"

    def __init__(self, **kw):
        super().__init__(**(dict(
            vocab_size=16384, hidden_size=768, num_hidden_layers=12,
            num_attention_heads=12, num_key_value_heads=4, head_dim=64,
            shared_size=768, num_experts=16, top_k=2, expert_size=576,
            pointer_heads=4, pointer_dim=32, pairs=65536, aux_loss_coef=0.01,
            xsa=True, gated=True, value_residual=True, unet_skips=True,
            max_position_embeddings=1000, bos_token_id=0, eos_token_id=1,
            use_cache=False, tie_word_embeddings=False,
        ) | kw))
        for name in ("vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads",
                     "num_key_value_heads", "head_dim", "shared_size", "num_experts", "top_k",
                     "expert_size", "pointer_heads", "pointer_dim", "max_position_embeddings"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} debe ser un entero positivo")
        if type(self.pairs) is not int or self.pairs < 0:
            raise ValueError("pairs debe ser un entero no negativo (0 desactiva la tabla)")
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


def rotate(x, cos, sin):
    a, b = norm(x).chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)


def dispatch_experts(rows, counts, up, down):
    """Ejecuta cada experto activo con F.linear directo, sin duplicar pesos en HBM ni relleno."""
    # Una lectura de tamaños por capa. unbind permite acumular los gradientes de cada pila una vez.
    pieces = [
        F.linear(F.relu(F.linear(r, u)).square(), d)
        for r, u, d in zip(rows.split(counts.tolist()), up.unbind(0), down.unbind(0))
        if len(r)
    ]
    return torch.cat(pieces, dim=0)


class SparseMoE(nn.Module):
    """Un experto compartido denso + E expertos finos ReLU² con enrutamiento sigmoide balanceado."""

    def __init__(self, c):
        super().__init__()
        d = c.hidden_size
        self.num_experts = c.num_experts
        self.top_k = c.top_k
        self.shared_up = nn.Linear(d, c.shared_size, False)
        self.shared_down = nn.Linear(c.shared_size, d, False)
        self.router = nn.Linear(d, c.num_experts, False)
        self.w_up = nn.Parameter(torch.empty(c.num_experts, c.expert_size, d))
        self.w_down = nn.Parameter(torch.empty(c.num_experts, d, c.expert_size))
        self.register_buffer("router_bias", torch.zeros(c.num_experts))
        self.register_buffer("_load_counts", torch.zeros(c.num_experts), persistent=False)

    def route(self, z):
        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            logits = F.linear(z.float(), self.router.weight.float())
            scores = logits.sigmoid()
            idx = (logits + self.router_bias.float()).topk(self.top_k, dim=-1).indices
            weights = scores.gather(-1, idx)
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            return idx, weights, logits

    def forward(self, z, aux_losses=None):
        out = self.shared_down(F.relu(self.shared_up(z)).square())
        x = z.flatten(0, 1)
        idx, weights, logits = self.route(x)
        flat = idx.flatten()
        # bincount de tamaño fijo en CUDA: torch.bincount sincroniza para averiguar el máximo.
        if flat.is_cuda:
            counts = flat.new_zeros(self.num_experts).scatter_add_(0, flat, torch.ones_like(flat))
        else:
            counts = torch.bincount(flat, minlength=self.num_experts)
        if self.training and torch.is_grad_enabled():
            self._load_counts.add_(counts)
        if aux_losses is not None:
            with torch.amp.autocast(device_type=z.device.type, enabled=False):
                probs = logits.softmax(dim=-1).mean(dim=0)
                frac = counts.float() / flat.numel()
                aux_losses.append(self.num_experts * (frac * probs).sum())

        _, order = flat.sort()
        tokens = order // self.top_k
        rows = x.index_select(0, tokens)
        y = dispatch_experts(rows, counts, self.w_up, self.w_down)
        w = weights.flatten().index_select(0, order).to(y.dtype)
        routed = torch.zeros_like(x).index_add_(0, tokens, (y * w[:, None]).to(x.dtype))
        return out + routed.view_as(z)


class Block(nn.Module):
    def __init__(self, c, layer_idx):
        super().__init__()
        d = c.hidden_size
        self.heads = c.num_attention_heads
        self.kv_heads = c.num_key_value_heads
        self.head_dim = c.head_dim
        self.kv_dim = self.kv_heads * self.head_dim
        self.xsa = c.xsa
        self.q_proj = nn.Linear(d, d, False)
        self.k_proj = nn.Linear(d, self.kv_dim, False)
        self.v_proj = nn.Linear(d, self.kv_dim, False)
        self.proj = nn.Linear(d, d, False)
        self.gate = nn.Parameter(torch.zeros(self.heads ** 2)) if c.gated else None
        self.mix = nn.Parameter(torch.zeros(d))
        self.gain = nn.Parameter(torch.full((self.heads, 1, 1), 1.5))
        self.v_mix = nn.Parameter(torch.full((self.kv_heads, 1, 1), -1.5)) if (c.value_residual and layer_idx > 0) else None
        decoder = (c.num_hidden_layers + 1) // 2 <= layer_idx < c.num_hidden_layers - 1
        self.unet = nn.Parameter(torch.zeros(d)) if c.unet_skips and decoder else None
        self.moe = SparseMoE(c)

    def attn_sublayer(self, x, start, v0, skip, cos, sin):
        b, t, d = x.shape
        x = x + self.mix.to(x.dtype) * start
        if self.unet is not None and skip is not None:
            x = x + self.unet.to(x.dtype) * skip
        z = norm(x)
        q = rotate(self.q_proj(z).view(b, t, self.heads, self.head_dim).transpose(1, 2), cos, sin) * self.gain.to(z.dtype)
        k = rotate(self.k_proj(z).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = self.v_proj(z).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        if v0 is None:
            v0 = v
        elif self.v_mix is not None:
            lam = self.v_mix.sigmoid().to(v.dtype)
            v = (1.0 - lam) * v + lam * v0
        # El backend eficiente sin Flash necesita tantas cabezas KV como Q.
        repeat = self.heads // self.kv_heads
        if repeat > 1 and q.dtype == torch.float32:
            k, v = k.repeat_interleave(repeat, 1), v.repeat_interleave(repeat, 1)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(k.size(1) != self.heads))
        if self.xsa:
            v_xsa = v.repeat_interleave(repeat, dim=1) if v.size(1) != self.heads else v
            u = F.normalize(v_xsa, dim=-1)
            a = a - (a * u).sum(-1, keepdim=True) * u
        a = a.transpose(1, 2)
        if self.gate is not None:
            gate = F.linear(z[..., :self.heads], self.gate.view(self.heads, self.heads))
            a = a * (2.0 * gate.sigmoid()).unsqueeze(-1)
        x = x + self.proj(a.reshape(b, t, d))
        return x, v0

    def forward(self, x, start, v0, skip, cos, sin, aux_losses=None):
        x, v0 = self.attn_sublayer(x, start, v0, skip, cos, sin)
        return x + self.moe(norm(x), aux_losses), v0


class CauceMoELM(PreTrainedModel):
    config_class = CauceMoEConfig
    _supports_sdpa = True

    def __init__(self, config):
        super().__init__(config)
        c, d = config, config.hidden_size
        self.tokens = nn.Embedding(c.vocab_size, d)
        self.lag = nn.Parameter(torch.zeros(d))
        self.layers = nn.ModuleList(Block(c, i) for i in range(c.num_hidden_layers))
        self.head = nn.Linear(d, c.vocab_size, False)
        ptr_total = c.pointer_heads * c.pointer_dim
        self.pointer = nn.Linear(d, 3 * ptr_total, False)
        self.pointer_temp = nn.Parameter(torch.full((c.pointer_heads, 1, 1), 1.65))
        self.pointer_mix = nn.Linear(d, c.pointer_heads, False)
        self.gate = nn.Linear(d, 1, False)
        if c.pairs:
            self.pairs = nn.Embedding(c.pairs, 64)
            self.lexproj, self.lexgate = nn.Linear(64, d, False), nn.Linear(d, 1, False)
        self.post_init()
        res_std = .02 / (2 * c.num_hidden_layers) ** .5
        for layer in self.layers:
            nn.init.normal_(layer.proj.weight, std=res_std)
            nn.init.normal_(layer.moe.shared_down.weight, std=res_std)
            nn.init.normal_(layer.moe.w_up, std=.02)
            nn.init.normal_(layer.moe.w_down, std=res_std)
            nn.init.normal_(layer.moe.router.weight, std=.02)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.pointer_mix.weight)
        if c.pairs:
            nn.init.zeros_(self.lexgate.weight)
        nn.init.normal_(self.head.weight, std=.007)

    def _init_weights(self, module):
        if isinstance(module, (nn.Embedding, nn.Linear)):
            nn.init.normal_(module.weight, std=.02)

    def get_input_embeddings(self):
        return self.tokens

    def get_output_embeddings(self):
        return self.head

    @torch.no_grad()
    def update_router_bias(self, gamma=0.01, *, log=False):
        """Ajusta el sesgo con los recuentos del paso completo, sumados entre réplicas."""
        counts = torch.stack([layer.moe._load_counts for layer in self.layers])
        avg = counts.mean(dim=1, keepdim=True)
        if gamma:
            changes = (avg - counts).sign()
        for i, layer in enumerate(self.layers):
            if gamma:
                layer.moe.router_bias.add_(changes[i], alpha=gamma)
            layer.moe._load_counts.zero_()
        if not log:
            return None
        counts = counts.cpu()
        loads = counts / counts.mean(dim=1, keepdim=True).clamp_min(1e-12)
        return dict(carga_min=round(loads.min().item(), 3), carga_max=round(loads.max().item(), 3),
                    activos_por_capa=counts.count_nonzero(dim=1).tolist(),
                    asignaciones_por_capa=counts.int().tolist())

    def distributions(self, ids, aux_losses=None):
        b, t = ids.shape
        pos = torch.arange(t, device=ids.device)
        half = self.config.head_dim // 2
        phase = pos[:, None] * 10000. ** (-torch.arange(half, device=ids.device) / half)
        x = self.tokens(ids)
        if x.device.type != "meta" and torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
        x = norm(x)
        prev_x = F.pad(x[:, :-1], (0, 0, 1, 0))
        x = x + self.lag.to(x.dtype) * prev_x * ids.ne(self.config.eos_token_id).unsqueeze(-1)
        if self.config.pairs:
            eos = self.config.eos_token_id
            prev = F.pad(ids[:, :-1], (1, 0), value=eos).masked_fill(ids.eq(eos), eos)
            pair = ((prev * 64513) ^ (ids * 92821)) % self.config.pairs
            extra = norm(self.lexproj(norm(self.pairs(pair).to(x.dtype))))
            x = x + extra * (self.lexgate(x) - 1.5).sigmoid()
        start = x
        cos, sin = phase.cos().to(x.dtype), phase.sin().to(x.dtype)
        v0 = None
        half_layers = self.config.num_hidden_layers // 2
        skips = []
        for i, layer in enumerate(self.layers):
            if self.config.unet_skips and 0 < i < half_layers:
                skips.append(x)
            skip = skips.pop() if layer.unet is not None else None
            x, v0 = layer(x, start, v0, skip, cos, sin, aux_losses)
        x = norm(x)

        # Puntero causal multicabeza sobre el documento actual
        hp, dp = self.config.pointer_heads, self.config.pointer_dim
        q, before, current = self.pointer(x).chunk(3, -1)
        key = current + F.pad(before[:, :-1], (0, 0, 1, 0))
        q = q.view(b, t, hp, dp).transpose(1, 2)
        key = key.view(b, t, hp, dp).transpose(1, 2)
        score = (norm(q) @ norm(key).mT).float() * (dp ** -0.5) * self.pointer_temp.float()
        doc = ids.eq(self.config.eos_token_id).cumsum(-1)
        allowed = (doc[:, :, None] == doc[:, None, :]).tril().unsqueeze(1)
        copy_heads = score.masked_fill(~allowed, -torch.inf).softmax(-1)
        mix = self.pointer_mix(x).float().softmax(-1)
        copy = (copy_heads * mix.transpose(1, 2).unsqueeze(-1)).sum(dim=1)
        return self.head(x), copy, self.gate(x).squeeze(-1).float() - 2.0

    def objective(self, ids, y, return_aux=False):
        aux_losses = [] if return_aux and self.training else None
        logits, copy, gate = self.distributions(ids, aux_losses)
        ce = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten(), reduction="none").view_as(y)
        match = (copy * (ids[:, None, :] == y[:, :, None])).sum(-1)
        nll = -torch.logaddexp(F.logsigmoid(-gate) - ce, F.logsigmoid(gate) + match.clamp_min(1e-30).log()).mean()
        if return_aux:
            return nll, torch.stack(aux_losses).mean() if aux_losses else nll.new_zeros(())
        return nll

    def forward(self, input_ids, attention_mask=None, labels=None, targets=None, return_aux=False, **kwargs):
        if targets is not None:
            return self.objective(input_ids, targets, return_aux)
        if attention_mask is not None and not attention_mask[:, 0].all():
            raise ValueError("Se requiere relleno a la derecha")
        logits, copy, gate = self.distributions(input_ids)
        prob = logits.float().softmax(-1) * (-gate).sigmoid().unsqueeze(-1)
        prob.scatter_add_(-1, input_ids[:, None, :].expand_as(copy), copy * gate.sigmoid().unsqueeze(-1))
        logp = prob.clamp_min(1e-38).log()
        loss = None if labels is None else F.nll_loss(logp[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
        return CausalLMOutput(loss=loss, logits=logp)


CauceMoEConfig.register_for_auto_class()
CauceMoELM.register_for_auto_class("AutoModelForCausalLM")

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
            shared_size=768, num_experts=16, top_k=2, expert_size=640,
            pointer_heads=4, pointer_dim=32, pairs=65536,
            xsa=True, gated=True, value_residual=True, unet_skips=True,
            max_position_embeddings=1000, bos_token_id=0, eos_token_id=1,
            use_cache=False, tie_word_embeddings=False,
        ) | kw))


def norm(x):
    return F.rms_norm(x, (x.size(-1),), eps=1e-6).to(x.dtype)


def rotate(x, cos, sin):
    a, b = norm(x).chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)


class SparseMoE(nn.Module):
    """Un experto compartido denso + E expertos finos ReLU² con enrutamiento sigmoide sin pérdida auxiliar."""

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

    def forward(self, z):
        # Experto compartido siempre activo
        out = self.shared_down(F.relu(self.shared_up(z)).square())
        b, t, d = z.shape
        x_flat = z.reshape(-1, d)
        n_tok = x_flat.size(0)

        # Enrutamiento sigmoide estilo DeepSeek-V3 con sesgo de balanceo fuera del gradiente
        scores = F.linear(x_flat.float(), self.router.weight.float()).sigmoid()
        sel_scores = scores + self.router_bias.unsqueeze(0)
        topk_idx = sel_scores.topk(self.top_k, dim=-1).indices
        topk_w = scores.gather(-1, topk_idx)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        if self.training and torch.is_grad_enabled():
            counts = torch.bincount(topk_idx.reshape(-1), minlength=self.num_experts).to(self._load_counts.dtype)
            self._load_counts.add_(counts)

        # Despacho ordenado por experto: exactamente top-k sin descartar tokens
        flat_exp = topk_idx.reshape(-1)
        flat_tok = torch.arange(n_tok, device=z.device).repeat_interleave(self.top_k)
        flat_w = topk_w.reshape(-1).to(x_flat.dtype)

        order = flat_exp.argsort(stable=False)
        sorted_tok = flat_tok.index_select(0, order)
        sorted_w = flat_w.index_select(0, order)
        counts = torch.bincount(flat_exp, minlength=self.num_experts).tolist()

        routed = torch.zeros_like(x_flat)
        offset = 0
        for e, cnt in enumerate(counts):
            if cnt == 0:
                continue
            tok_e = sorted_tok[offset : offset + cnt]
            w_e = sorted_w[offset : offset + cnt].unsqueeze(-1)
            x_e = x_flat.index_select(0, tok_e)
            h_e = F.relu(F.linear(x_e, self.w_up[e])).square()
            y_e = F.linear(h_e, self.w_down[e])
            routed.index_add_(0, tok_e, (y_e * w_e).to(routed.dtype))
            offset += cnt

        return out + routed.view(b, t, d)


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
        half = c.num_hidden_layers // 2
        self.unet = nn.Parameter(torch.zeros(d)) if (c.unet_skips and layer_idx >= half) else None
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
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(self.kv_heads != self.heads))
        if self.xsa:
            v_xsa = v.repeat_interleave(self.heads // self.kv_heads, dim=1) if self.kv_heads != self.heads else v
            u = F.normalize(v_xsa, dim=-1)
            a = a - (a * u).sum(-1, keepdim=True) * u
        a = a.transpose(1, 2)
        if self.gate is not None:
            gate = F.linear(z[..., :self.heads], self.gate.view(self.heads, self.heads))
            a = a * (2.0 * gate.sigmoid()).unsqueeze(-1)
        x = x + self.proj(a.reshape(b, t, d))
        return x, v0

    def forward(self, x, start, v0, skip, cos, sin):
        x, v0 = self.attn_sublayer(x, start, v0, skip, cos, sin)
        return x + self.moe(norm(x)), v0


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
    def update_router_bias(self, gamma=1e-3):
        """Balanceo sin pérdida auxiliar (DeepSeek-V3) usando las cuentas acumuladas del paso."""
        stats = []
        for layer in self.layers:
            counts = layer.moe._load_counts
            total = counts.sum()
            if total > 0:
                avg = total / layer.moe.num_experts
                if gamma > 0:
                    layer.moe.router_bias.add_(torch.sign(avg - counts), alpha=gamma)
                stats.append((counts.min().item() / avg.item(), counts.max().item() / avg.item()))
            counts.zero_()
        if not stats:
            return None
        return (min(a for a, _ in stats), max(b for _, b in stats))

    def distributions(self, ids):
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
            if i < half_layers:
                skips.append(x)
                skip = None
            else:
                skip = skips[self.config.num_hidden_layers - 1 - i]
            x, v0 = layer(x, start, v0, skip, cos, sin)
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

    def objective(self, ids, y):
        logits, copy, gate = self.distributions(ids)
        ce = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten(), reduction="none").view_as(y)
        match = (copy * (ids[:, None, :] == y[:, :, None])).sum(-1)
        return -torch.logaddexp(F.logsigmoid(-gate) - ce, F.logsigmoid(gate) + match.clamp_min(1e-30).log()).mean()

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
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

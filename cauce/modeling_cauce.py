"""Transformer causal con una distribución de copia sobre el contexto leído."""
import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput


class CauceConfig(PretrainedConfig):
    model_type = "cauce"

    def __init__(self, **kw):
        super().__init__(**(dict(vocab_size=16384, hidden_size=768, num_hidden_layers=12,
                                 intermediate_size=2432, head_dim=64, pointer=64, xsa=False, gated=False, pairs=0,
                                 max_position_embeddings=1000, bos_token_id=0, eos_token_id=1,
                                 use_cache=False, tie_word_embeddings=True) | kw))


def norm(x):
    return F.rms_norm(x, (x.size(-1),), eps=1e-6).to(x.dtype)


def rotate(x, cos, sin):
    a, b = norm(x).chunk(2, -1)
    return torch.cat((a*cos - b*sin, b*cos + a*sin), -1)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, h = c.hidden_size, c.intermediate_size
        self.heads = d // c.head_dim
        self.xsa = c.xsa
        self.gate = nn.Parameter(torch.zeros(self.heads**2)) if c.gated else None
        self.qkv, self.proj = nn.Linear(d, 3*d, False), nn.Linear(d, d, False)
        self.up, self.down = nn.Linear(d, h, False), nn.Linear(h, d, False)
        self.mix = nn.Parameter(torch.zeros(d))
        self.gain = nn.Parameter(torch.full((self.heads, 1, 1), 1.5))

    def forward(self, x, start, cos, sin):
        b, t, d = x.shape
        x = x + self.mix.to(x.dtype)*start
        z = norm(x)
        q, k, v = self.qkv(z).view(b, t, 3, self.heads, -1).transpose(1, 3).unbind(2)
        q = rotate(q, cos, sin)*self.gain.to(q.dtype)
        a = F.scaled_dot_product_attention(q, rotate(k, cos, sin), v, is_causal=True)
        if self.xsa:
            u = F.normalize(v, dim=-1)
            a = a - (a*u).sum(-1, keepdim=True)*u
        a = a.transpose(1, 2)
        if self.gate is not None:
            gate = F.linear(z[..., :self.heads], self.gate.view(self.heads, self.heads))
            a = a * (2*gate.sigmoid()).unsqueeze(-1)
        x = x + self.proj(a.reshape(b, t, d))
        return x + self.down(F.relu(self.up(norm(x))).square())


class CauceLM(PreTrainedModel):
    config_class = CauceConfig
    _supports_sdpa = True
    _tied_weights_keys = ["head.weight"]

    def __init__(self, config):
        super().__init__(config)
        c, d = config, config.hidden_size
        self.tokens = nn.Embedding(c.vocab_size, d)
        self.lag = None if c.tie_word_embeddings else nn.Parameter(torch.zeros(d))
        self.layers = nn.ModuleList(Block(c) for _ in range(c.num_hidden_layers))
        self.read = nn.Linear(d, d, False) if c.tie_word_embeddings else nn.Identity()
        self.head = nn.Linear(d, c.vocab_size, False)
        self.pointer = nn.Linear(d, 3*c.pointer, False)
        self.gate = nn.Linear(d, 1, False)
        if c.pairs:
            self.pairs = nn.Embedding(c.pairs, 64)
            self.lexproj, self.lexgate = nn.Linear(64, d, False), nn.Linear(d, 1, False)
        self.post_init()
        for layer in self.layers:
            for proj in (layer.proj, layer.down):
                nn.init.normal_(proj.weight, std=.02/(2*c.num_hidden_layers)**.5)
        nn.init.zeros_(self.gate.weight)
        if c.pairs:
            nn.init.zeros_(self.lexgate.weight)
        if not c.tie_word_embeddings:
            nn.init.normal_(self.head.weight, std=.007)

    def _init_weights(self, module):
        if isinstance(module, (nn.Embedding, nn.Linear)):
            nn.init.normal_(module.weight, std=.02)

    def get_input_embeddings(self):
        return self.tokens

    def get_output_embeddings(self):
        return self.head

    def distributions(self, ids):
        pos = torch.arange(ids.size(1), device=ids.device)
        half = self.config.head_dim // 2
        phase = pos[:, None] * 10000.**(-torch.arange(half, device=ids.device)/half)
        x = self.tokens(ids)
        if x.device.type != "meta" and torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
        x = norm(x)
        if self.lag is not None:
            prev = F.pad(x[:, :-1], (0, 0, 1, 0))
            x = x + self.lag.to(x.dtype)*prev*ids.ne(self.config.eos_token_id).unsqueeze(-1)
        if self.config.pairs:
            eos = self.config.eos_token_id
            prev = F.pad(ids[:, :-1], (1, 0), value=eos).masked_fill(ids.eq(eos), eos)
            pair = ((prev*64513) ^ (ids*92821)) % self.config.pairs
            extra = norm(self.lexproj(norm(self.pairs(pair).to(x.dtype))))
            x = x + extra*(self.lexgate(x)-1.5).sigmoid()
        start = x
        cos, sin = phase.cos().to(x.dtype), phase.sin().to(x.dtype)
        for layer in self.layers:
            x = layer(x, start, cos, sin)
        x = norm(x)
        q, before, current = self.pointer(x).chunk(3, -1)
        # La clave de j combina el prefijo anterior y el token j, que es también su valor.
        key = current + F.pad(before[:, :-1], (0, 0, 1, 0))
        score = (norm(q) @ norm(key).mT).float() * self.config.pointer**-.5
        if self.config.pairs:
            score = 1.65*score
        doc = ids.eq(self.config.eos_token_id).cumsum(-1)
        allowed = (doc[:, :, None] == doc[:, None, :]).tril()
        copy = score.masked_fill(~allowed, -torch.inf).softmax(-1)
        return self.head(norm(self.read(x))), copy, self.gate(x).squeeze(-1).float() - 2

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


CauceConfig.register_for_auto_class()
CauceLM.register_for_auto_class("AutoModelForCausalLM")

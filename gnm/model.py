"""GnM decoder (Yao & Chen, AIMC 2025), reimplemented to load the released checkpoints.

Matches the released implementation (not every detail of the paper):
  * 12 pre-LN decoder layers, d_model 512, 8 heads, FFN 2048 with ReLU, dropout 0.1,
    no biases in attention, no final LayerNorm before the output projection.
  * Token embedding scaled by sqrt(d_model); absolute sinusoidal positions added after
    a second dropout (the paper says "relative"; the released code uses absolute).
  * Style adapters after 0-indexed layers (1, 3, 5, 7, 9): x + W2 GELU(W1 [x ; c]),
    W1: 2d -> 2d, W2: 2d -> d. The condition c is the (scaled, dropped-out) embedding of
    the first token, which is always the composer token.
  * Untied output projection with bias.
Parameter names and shapes equal the released state_dict, so their .pt files load with
strict=True. Generation uses a KV cache (the released code re-runs the whole prefix).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

RELEASED_ADAPTERS = [1, 3, 5, 7, 9]


@dataclass
class GnMConfig:
    vocab_size: int
    pad_id: int
    n_layer: int = 12
    n_head: int = 8
    d_model: int = 512
    d_ff: int = 2048
    dropout: float = 0.1
    max_len: int = 2400
    adapter_positions: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


class SelfAttention(nn.Module):
    """Same parameters as nn.MultiheadAttention(bias=False): in_proj_weight (3d, d) holding
    q, k, v stacked, and out_proj (d -> d, no bias)."""

    def __init__(self, d_model, n_head, dropout):
        super().__init__()
        self.n_head, self.dropout = n_head, dropout
        self.in_proj_weight = nn.Parameter(torch.empty(3 * d_model, d_model))
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.xavier_uniform_(self.in_proj_weight)

    def forward(self, x, cache=None):
        B, T, C = x.shape
        q, k, v = F.linear(x, self.in_proj_weight).view(B, T, 3, self.n_head, C // self.n_head) \
                   .permute(2, 0, 3, 1, 4)
        if cache is not None:
            if cache["k"] is not None:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        S = k.size(2)
        if S == T:
            mask, causal = None, True
        else:      # T new tokens attending to S cached + new keys
            mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(S - T)
            causal = False
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.out_proj(y.transpose(1, 2).reshape(B, T, C))


class DecoderLayer(nn.Module):
    def __init__(self, d_model, d_ff, n_head, dropout):
        super().__init__()
        self.self_attn = SelfAttention(d_model, n_head, dropout)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(d_ff, d_model), nn.Dropout(dropout))
        self.layernorm1 = nn.LayerNorm(d_model)
        self.layernorm2 = nn.LayerNorm(d_model)

    def forward(self, x, cache=None):
        x = x + self.self_attn(self.layernorm1(x), cache)
        return x + self.ffn(self.layernorm2(x))


class StyleAdapter(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.linear1 = nn.Linear(2 * d_model, 2 * d_model)
        self.linear2 = nn.Linear(2 * d_model, d_model)

    def forward(self, x, cond):
        """x (B, T, C), cond (B, C)."""
        h = torch.cat([x, cond[:, None].expand(-1, x.size(1), -1)], dim=-1)
        return x + self.linear2(F.gelu(self.linear1(h)))


class SinusoidalPositions(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.register_buffer("inv_freq", 1 / (10000 ** (torch.arange(0.0, d_model, 2.0) / d_model)))

    def forward(self, positions):                     # (T,) float -> (T, C)
        s = torch.outer(positions, self.inv_freq)
        return torch.cat([s.sin(), s.cos()], dim=-1)


class Decoder(nn.Module):
    def __init__(self, cfg: GnMConfig):
        super().__init__()
        self.drop = nn.Dropout(cfg.dropout)
        self.layers = nn.ModuleList(DecoderLayer(cfg.d_model, cfg.d_ff, cfg.n_head, cfg.dropout)
                                    for _ in range(cfg.n_layer))
        self.pos_emb = SinusoidalPositions(cfg.d_model)
        for p in cfg.adapter_positions:
            if not 0 <= p < cfg.n_layer:
                raise ValueError(f"adapter position {p} out of range")
        self.adapters = nn.ModuleDict({str(p): StyleAdapter(cfg.d_model)
                                       for p in cfg.adapter_positions})


class WordEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model, pad_id):
        super().__init__()
        self.emb_lookup = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.scale = math.sqrt(d_model)

    def forward(self, tokens):
        return self.emb_lookup(tokens) * self.scale


class GnMTransformer(nn.Module):
    def __init__(self, cfg: GnMConfig):
        super().__init__()
        self.cfg = cfg
        self.word_emb = WordEmbedding(cfg.vocab_size, cfg.d_model, cfg.pad_id)
        self.emb_dropout = nn.Dropout(cfg.dropout)
        self.decoder = Decoder(cfg)
        self.dec_out_proj = nn.Linear(cfg.d_model, cfg.vocab_size)
        self.apply(_released_init)

    def forward(self, tokens, cache=None, cond=None):
        """tokens (B, T) -> logits (B, T, V). For cached decoding pass `cache` (from
        new_cache()) and keep feeding new tokens; the style condition is taken from the
        first call's first token and stored in the cache."""
        offset = 0 if cache is None else cache["len"]
        x = self.emb_dropout(self.word_emb(tokens))
        if cache is not None and cache["cond"] is not None:
            cond = cache["cond"]
        elif cond is None:
            cond = x[:, 0]
        if cache is not None:
            cache["cond"] = cond
        x = self.decoder.drop(x)
        pos = torch.arange(offset, offset + tokens.size(1), device=tokens.device, dtype=torch.float)
        x = x + self.decoder.pos_emb(pos).to(x.dtype)
        for i, layer in enumerate(self.decoder.layers):
            x = layer(x, None if cache is None else cache["layers"][i])
            if str(i) in self.decoder.adapters:
                x = self.decoder.adapters[str(i)](x, cond)
        if cache is not None:
            cache["len"] += tokens.size(1)
        return self.dec_out_proj(self.decoder.drop(x))

    def new_cache(self):
        return {"len": 0, "cond": None,
                "layers": [{"k": None, "v": None} for _ in self.decoder.layers]}

    def loss(self, inp, tgt, reduction="mean"):
        logits = self(inp)
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), tgt.reshape(-1),
                               ignore_index=self.cfg.pad_id, reduction=reduction)


def _released_init(m):
    """The released weights_init: N(0, 0.01) for Linear/Embedding weights, zero biases,
    LayerNorm weight N(1, 0.01). The attention in_proj keeps its Xavier init."""
    if isinstance(m, (nn.Linear, nn.Embedding)):
        nn.init.normal_(m.weight, 0.0, 0.01)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.LayerNorm):
        nn.init.normal_(m.weight, 1.0, 0.01)
        nn.init.zeros_(m.bias)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def detect_adapters(state_dict) -> list[int]:
    return sorted({int(k.split(".")[2]) for k in state_dict if k.startswith("decoder.adapters.")})


def load_weights(path, vocab, map_location="cpu", adapter_positions=None, strict=True):
    """Builds a model for `vocab` and loads either a released raw state_dict or one of our
    checkpoints ({"model": ..., "config": ...}). Adapter positions are inferred from the
    weights unless given (pass RELEASED_ADAPTERS to add fresh adapters for fine-tuning)."""
    obj = torch.load(path, map_location=map_location, weights_only=False)
    sd = dict(obj["model"] if isinstance(obj, dict) and "model" in obj else obj)
    n_old = sd["word_emb.emb_lookup.weight"].shape[0]
    if n_old < vocab.size:
        # Extended vocabulary: ids < n_old are unchanged. Each new row of the embedding and
        # output layer starts as a copy of a related released token: BarTempo_<bpm> from the
        # nearest released Tempo class, anything else (e.g. Composer_Schubert) from Composer_None.
        none_id = vocab.event2idx.get("Composer_None", 0)
        classes = {int(e.split("_")[1]): i for e, i in vocab.event2idx.items()
                   if e.startswith("Tempo_") and i < n_old and e.split("_")[1].isdigit()}

        def source(i):
            name = vocab.idx2event.get(i, "")
            if name.startswith("BarTempo_") and classes:
                bpm = float(name.split("_")[1])
                return classes[min(classes, key=lambda c: abs(math.log(c) - math.log(bpm)))]
            return none_id
        src = torch.tensor([source(i) for i in range(n_old, vocab.size)])
        for key in ("word_emb.emb_lookup.weight", "dec_out_proj.weight", "dec_out_proj.bias"):
            sd[key] = torch.cat([sd[key], sd[key][src].clone()], dim=0)
        print(f"Grew vocabulary rows {n_old} -> {vocab.size} (BarTempo rows from the nearest "
              f"Tempo class, other new rows from Composer_None)")
    elif n_old > vocab.size:
        raise ValueError(f"checkpoint has {n_old} token rows but the vocabulary has {vocab.size}")
    found = detect_adapters(sd)
    cfg = GnMConfig(vocab_size=vocab.size, pad_id=vocab.pad_id,
                    adapter_positions=found if adapter_positions is None else adapter_positions)
    model = GnMTransformer(cfg)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if not strict:     # fresh adapters on top of a generality checkpoint are expected
        missing = [k for k in missing if not k.startswith("decoder.adapters.")]
    if missing or unexpected:
        raise RuntimeError(f"state_dict mismatch. missing={missing} unexpected={unexpected}")
    return model, obj

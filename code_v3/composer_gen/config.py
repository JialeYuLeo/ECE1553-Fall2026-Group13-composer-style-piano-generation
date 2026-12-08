"""Model configs. Defaults match the proposal (all generators ~5M params)."""
from dataclasses import dataclass
from typing import Literal

StyleMode = Literal["label", "encoder", "prompt"]


@dataclass
class TransformerConfig:
    """Models B, C, D. Only `style_mode` differs between them."""
    vocab_size: int = 400          # set from the MidiTok tokenizer
    pad_id: int = 0
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    mlp_ratio: int = 4
    context: int = 1024            # includes the style prefix slot, if any
    dropout: float = 0.1
    rope_base: float = 10_000.0

    style_mode: StyleMode = "label"
    n_styles: int = 5              # composers incl. OTHER (label mode)
    style_dim: int = 128           # judge embedding size (encoder mode)
    cfg_drop_prob: float = 0.12    # style dropped this often in training (CFG)


@dataclass
class LSTMConfig:
    """Model A."""
    vocab_size: int = 400
    pad_id: int = 0
    d_embed: int = 256
    d_hidden: int = 512
    n_layers: int = 2
    dropout: float = 0.1
    n_styles: int = 5
    cfg_drop_prob: float = 0.12


@dataclass
class JudgeConfig:
    """Model J: bidirectional encoder -> style embedding -> composer logits."""
    vocab_size: int = 400
    pad_id: int = 0
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    mlp_ratio: int = 4
    context: int = 512
    dropout: float = 0.1
    rope_base: float = 10_000.0
    n_classes: int = 4             # the 4 named composers (chance = 25%)
    style_dim: int = 128

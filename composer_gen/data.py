"""MAESTRO v3 -> REMI tokens -> datasets for A, B, C, D and J."""
from __future__ import annotations

import pickle
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

MAESTRO_URL = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip"
OTHER = "OTHER"


def _ri(n: int, g: torch.Generator | None = None) -> int:
    """Random int in [0, n). Uses torch RNG so DataLoader workers get distinct streams."""
    return int(torch.randint(n, (1,), generator=g))


# --------------------------------------------------------------------------- download
def download_maestro(root: str | Path) -> Path:
    """Downloads + extracts the MIDI-only release (~57 MB). Returns the CSV path."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    def complete_metadata():
        for csv in root.rglob("maestro-v3.0.0.csv"):
            midi_files = pd.read_csv(csv, usecols=["midi_filename"]).midi_filename
            if len(midi_files) and all((csv.parent / name).is_file() for name in midi_files):
                return csv
        return None

    ready = complete_metadata()
    if ready is not None:
        print("Using local MAESTRO:", ready.parent)
        return ready
    zpath = root / "maestro-v3.0.0-midi.zip"
    if not zpath.exists():
        print("downloading MAESTRO v3 MIDI ...")
        pending = zpath.with_suffix(".zip.part")
        urllib.request.urlretrieve(MAESTRO_URL, pending)
        pending.replace(zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(root)
    ready = complete_metadata()
    if ready is None:
        raise FileNotFoundError(f"MAESTRO extraction is incomplete in {root}")
    return ready


# --------------------------------------------------------------------------- composers
@dataclass
class ComposerPlan:
    named: list[str]                 # style ids 0..3
    held_out: str                    # never trained on
    counts: pd.DataFrame             # pieces per composer
    n_styles: int = field(init=False)

    def __post_init__(self):
        self.n_styles = len(self.named) + 1   # + OTHER

    def style_of(self, composer: str) -> int:
        """0..len(named)-1 named, len(named) = OTHER, -1 = held out."""
        if composer == self.held_out:
            return -1
        return self.named.index(composer) if composer in self.named else len(self.named)

    @property
    def style_names(self) -> list[str]:
        return self.named + [OTHER]


def plan_composers(df: pd.DataFrame, n_named: int = 4, held_out: str | None = None,
                   named: list[str] | None = None) -> ComposerPlan:
    """Named composers are `named` if given, else the top `n_named` by distinct pieces
    (titles). Joint credits such as 'A / B' count toward OTHER. The held-out composer
    defaults to the highest-ranked composer not named."""
    solo = df[~df.canonical_composer.str.contains("/")]
    counts = (solo.groupby("canonical_composer")
              .agg(pieces=("canonical_title", "nunique"), recordings=("midi_filename", "size"),
                   hours=("duration", lambda s: s.sum() / 3600))
              .sort_values(["pieces", "hours"], ascending=False))
    ranked = list(counts.index)
    if named is None:
        named = ranked[:n_named]
    missing = [c for c in list(named) + ([held_out] if held_out else []) if c not in ranked]
    if missing:
        raise ValueError(f"not in MAESTRO (check spelling/accents): {missing}")
    if held_out is None:
        held_out = next(c for c in ranked if c not in named)
    assert held_out not in named
    return ComposerPlan(named, held_out, counts)


# --------------------------------------------------------------------------- tokenizer
def build_tokenizer():
    from miditok import REMI, TokenizerConfig
    cfg = TokenizerConfig(
        pitch_range=(21, 109), beat_res={(0, 4): 8, (4, 12): 4}, num_velocities=32,
        use_chords=False, use_rests=False, use_tempos=False, use_time_signatures=False,
        use_programs=False, use_sustain_pedals=False,
        special_tokens=["PAD", "BOS", "EOS", "MASK"],
    )
    return REMI(cfg)


@dataclass
class Vocab:
    size: int
    pad: int
    bos: int
    eos: int
    bar: int
    banned: list[int]                # never sampled (specials)
    transpose_table: np.ndarray      # (2K+1, V): id after shifting by k-K semitones, -1 if out of range
    max_shift: int
    pitch_of: dict                   # id -> MIDI pitch for Pitch_* tokens
    mask: int = -1                   # MASK token: D's "no reference" placeholder (v3)

    @classmethod
    def from_tokenizer(cls, tok, max_shift: int = 3) -> "Vocab":
        v = tok.vocab
        V = len(tok)
        pitch_of = {i: int(s.split("_")[1]) for s, i in v.items() if s.startswith("Pitch_")}
        table = np.tile(np.arange(V), (2 * max_shift + 1, 1))
        for row, k in enumerate(range(-max_shift, max_shift + 1)):
            for i, p in pitch_of.items():
                table[row, i] = v.get(f"Pitch_{p + k}", -1)
        specials = [v[s] for s in ("PAD_None", "BOS_None", "EOS_None", "MASK_None")]
        return cls(V, v["PAD_None"], v["BOS_None"], v["EOS_None"], v["Bar_None"], specials,
                   table, max_shift, pitch_of, mask=v["MASK_None"])

    def transpose(self, ids: np.ndarray, k: int) -> np.ndarray:
        """Shift every pitch by k semitones; returns ids unchanged if any note falls off."""
        if k == 0:
            return ids
        out = self.transpose_table[k + self.max_shift][ids]
        return ids if (out < 0).any() else out


# --------------------------------------------------------------------------- corpus
@dataclass
class Piece:
    ids: np.ndarray          # int16 token ids
    bars: np.ndarray         # positions of Bar tokens
    composer: str
    style: int               # see ComposerPlan.style_of
    split: str
    title: str
    uid: int = -1


def _load_score(path):
    from symusic import Score, Track
    s = Score(str(path))
    if len(s.tracks) == 1:
        return s
    merged = Track(program=0)
    for t in s.tracks:
        for n in t.notes:
            merged.notes.append(n)
    merged.notes.sort(key=lambda n: (n.time, n.pitch))
    out = Score(s.ticks_per_quarter)
    out.tracks.append(merged)
    return out


def tokenize_corpus(df: pd.DataFrame, midi_root: Path, tok, plan: ComposerPlan,
                    cache: Path | None = None) -> list[Piece]:
    if cache is not None and Path(cache).exists():
        with open(cache, "rb") as f:
            return pickle.load(f)
    bar = tok.vocab["Bar_None"]
    pieces = []
    for i, r in enumerate(df.itertuples()):
        seq = tok.encode(_load_score(Path(midi_root) / r.midi_filename))
        ids = np.asarray((seq[0] if isinstance(seq, list) else seq).ids, dtype=np.int16)
        if len(ids) < 600:
            continue
        pieces.append(Piece(ids, np.flatnonzero(ids == bar), r.canonical_composer,
                            plan.style_of(r.canonical_composer), r.split, r.canonical_title,
                            uid=len(pieces)))
        if (i + 1) % 200 == 0:
            print(f"  tokenized {i + 1}/{len(df)}")
    if cache is not None:
        with open(cache, "wb") as f:
            pickle.dump(pieces, f)
    return pieces


def select(pieces, split=None, styles=None, exclude_held_out=True):
    out = []
    for p in pieces:
        if split is not None and p.split != split:
            continue
        if exclude_held_out and p.style == -1:
            continue
        if styles is not None and p.style not in styles:
            continue
        out.append(p)
    return out


def window(p: Piece, length: int, g=None, bar_aligned=True) -> np.ndarray:
    """Random window of exactly `length` tokens (starting at a Bar token if possible)."""
    hi = len(p.ids) - length
    if hi <= 0:
        return np.pad(p.ids, (0, length - len(p.ids)))      # pad id 0
    if bar_aligned:
        starts = p.bars[p.bars <= hi]
        if len(starts):
            s = int(starts[_ri(len(starts), g)])
            return p.ids[s:s + length]
    s = _ri(hi + 1, g)
    return p.ids[s:s + length]


class _Sampler:
    """Length-weighted choice of a piece."""

    def __init__(self, pieces):
        self.pieces = pieces
        w = torch.tensor([len(p.ids) for p in pieces], dtype=torch.float)
        self.w = w / w.sum()

    def pick(self, g=None) -> Piece:
        return self.pieces[int(torch.multinomial(self.w, 1, generator=g))]


class StyleBalancedSampler:
    """v3: picks a named composer with probability `named_frac` (uniformly among the named
    composers present), otherwise a piece from everything else (OTHER); length-weighted
    within the chosen group."""

    def __init__(self, pieces, named_ids, named_frac: float = 0.8):
        named_ids = tuple(named_ids)
        self.named = [_Sampler([p for p in pieces if p.style == c]) for c in named_ids
                      if any(p.style == c for p in pieces)]
        named_set = set(named_ids)
        rest = [p for p in pieces if p.style not in named_set]
        self.rest = _Sampler(rest) if rest else None
        if not self.named and self.rest is None:
            raise ValueError("StyleBalancedSampler requires at least one piece")
        if not 0 <= named_frac <= 1:
            raise ValueError("named_frac must be between 0 and 1")
        self.named_frac = named_frac if self.named and self.rest is not None else float(bool(self.named))

    def pick(self, g=None) -> Piece:
        if float(torch.rand(1, generator=g)) < self.named_frac:
            return self.named[_ri(len(self.named), g)].pick(g)
        return self.rest.pick(g)


# --------------------------------------------------------------------------- style banks
class StyleBank:
    """Reference material for C (judge embeddings) and D (reference bars), grouped by
    style label. Always drawn from a different piece than the one being modelled."""

    def __init__(self, pieces: list[Piece], key=lambda p: p.style):
        self.groups: dict = {}
        for p in pieces:
            self.groups.setdefault(key(p), []).append(p)
        self.emb: dict[int, np.ndarray] = {}    # piece uid -> (M, D) judge embeddings

    def _others(self, group, exclude: Piece | None):
        cands = [p for p in self.groups[group] if exclude is None or p.uid != exclude.uid]
        return cands or self.groups[group]

    def ref_bars(self, group, length, exclude=None, g=None) -> np.ndarray:
        c = self._others(group, exclude)
        return window(c[_ri(len(c), g)], length, g)

    @torch.no_grad()
    def compute_embeddings(self, judge, n_clips=8, clip_len=512, device="cpu", seed=0):
        g = torch.Generator().manual_seed(seed)
        judge.eval()
        for plist in self.groups.values():
            for p in plist:
                clips = np.stack([window(p, clip_len, g, bar_aligned=False) for _ in range(n_clips)])
                e = judge.embed(torch.as_tensor(clips.astype(np.int64), device=device))
                self.emb[p.uid] = e.float().cpu().numpy()

    def style_vec(self, group, k=4, exclude=None, g=None) -> np.ndarray:
        """Mean of k clip embeddings from k different pieces (GE2E-style centroid)."""
        c = self._others(group, exclude)
        vs = []
        for _ in range(k):
            e = self.emb[c[_ri(len(c), g)].uid]
            vs.append(e[_ri(len(e), g)])
        v = np.mean(vs, 0)
        return v / (np.linalg.norm(v) + 1e-8)


# --------------------------------------------------------------------------- datasets
class GeneratorChunks(Dataset):
    """Training/eval chunks for A-D.

    mode 'label'   -> {"tokens", "style_id"}
    mode 'encoder' -> {"tokens", "style_vec"}
    mode 'prompt'  -> {"tokens" = ref(R) + BOS + chunk, "loss_mask"}
    mode 'plain'   -> {"tokens"}  (v3 pretraining: no style at all)
    For 'prompt' the chunk is chunk_len - R - 1 tokens so every mode fits the same context.
    fixed=True gives deterministic windows (validation/test).
    v3: `sampler` overrides the length-weighted piece choice (e.g. StyleBalancedSampler);
    `null_ref_prob` replaces D's reference with MASK tokens this often (style dropout,
    which gives D a guidance dial like B and C).
    """

    def __init__(self, pieces, vocab: Vocab, mode: str, n_items: int, chunk_len=1024,
                 bank: StyleBank | None = None, ref_len=128, augment=False, fixed=False,
                 seed=0, eval_len: int | None = None, sampler=None, null_ref_prob: float = 0.0):
        self.pieces, self.vocab, self.mode = pieces, vocab, mode
        self.n, self.bank, self.ref_len, self.augment = n_items, bank, ref_len, augment
        self.fixed, self.seed = fixed, seed
        self.sampler = sampler or _Sampler(pieces)
        self.null_ref_prob = null_ref_prob
        body = chunk_len - ref_len - 1 if mode == "prompt" else chunk_len
        self.body_len = eval_len or body

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + i) if self.fixed else None
        p = self.sampler.pick(g)
        ids = window(p, self.body_len, g).astype(np.int64)
        k = _ri(2 * self.vocab.max_shift + 1, g) - self.vocab.max_shift if self.augment else 0
        ids = self.vocab.transpose(ids, k)
        out = {}
        if self.mode == "label":
            out["style_id"] = torch.tensor(p.style)
        elif self.mode == "encoder":
            out["style_vec"] = torch.as_tensor(self.bank.style_vec(p.style, exclude=p, g=g))
        elif self.mode == "prompt":
            ref = self.vocab.transpose(self.bank.ref_bars(p.style, self.ref_len, p, g).astype(np.int64), k)
            if self.null_ref_prob > 0 and float(torch.rand(1, generator=g)) < self.null_ref_prob:
                ref = np.full(self.ref_len, self.vocab.mask, dtype=np.int64)
            mask = np.r_[np.zeros(self.ref_len + 1, bool), np.ones(len(ids), bool)]
            ids = np.r_[ref, [self.vocab.bos], ids]
            out["loss_mask"] = torch.as_tensor(mask)
        out["tokens"] = torch.as_tensor(ids)
        return out


class JudgeClips(Dataset):
    """Class-balanced 512-token clips from the named composers, any start position."""

    def __init__(self, pieces, vocab: Vocab, n_classes: int, n_items: int, clip_len=512,
                 augment=False, fixed=False, seed=0):
        self.by_class = [_Sampler([p for p in pieces if p.style == c]) for c in range(n_classes)]
        self.vocab, self.n, self.clip_len = vocab, n_items, clip_len
        self.augment, self.fixed, self.seed = augment, fixed, seed

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + i) if self.fixed else None
        c = i % len(self.by_class) if self.fixed else _ri(len(self.by_class), g)
        p = self.by_class[c].pick(g)
        ids = window(p, self.clip_len, g, bar_aligned=False).astype(np.int64)
        if self.augment:
            ids = self.vocab.transpose(ids, _ri(2 * self.vocab.max_shift + 1, g) - self.vocab.max_shift)
        return {"tokens": torch.as_tensor(ids), "labels": torch.tensor(c)}

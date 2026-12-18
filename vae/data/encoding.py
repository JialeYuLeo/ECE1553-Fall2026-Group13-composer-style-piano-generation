"""Build the prior vocabulary and encode voice-separated windows."""

import numpy as np
import torch

from vae.data import voices as voice
from vae.data.maestro import sample_ids
from vae.runtime import DEVICE, amp, atomic_npz
from vae.settings import BLOCKS, CODEBOOK_SIZE, WINDOW_STEPS


@torch.inference_mode()
def encode(codec, buf, cfg):
    src = buf.reshape(-1, 32, 22, 2)
    result = []
    for j in range(0, len(src), cfg["batch"]):
        x = torch.as_tensor(src[j : j + cfg["batch"]], device=DEVICE, dtype=torch.long)
        with amp(cfg):
            _, codes, _ = codec.encode(x)
        result.append(torch.cat(codes, -1).short().cpu().numpy())
    return np.concatenate(result).reshape(-1, WINDOW_STEPS, 5)


class CodeBank:
    """One window per row. Pair the two melody codes into a single token per step."""

    def __init__(self, path, raw, empty, vocab=None):
        self.source, self.empty = raw, empty
        self.record, self.starts = raw.windows
        self.families = raw.families
        self.labels = np.asarray(list(raw.table.values()))[self.record]
        with np.load(path, allow_pickle=False) as f:
            z, self.pitch = f["codes"], f["pitch"]
        self.codes = z
        pair = z[:, :, 0].astype(np.int32) * CODEBOOK_SIZE + z[:, :, 1]
        rest = int(empty[0]) * CODEBOOK_SIZE + int(empty[1])
        if vocab is None:
            seen = np.unique(pair)
            vocab = np.r_[np.int32(rest), seen[seen != rest]]
        self.vocab = vocab
        lookup = np.full(CODEBOOK_SIZE * CODEBOOK_SIZE, len(vocab), dtype=np.int32)
        lookup[vocab] = np.arange(len(vocab))
        self.tokens = lookup[pair]
        self.counts = dict(
            melody=(self.tokens < len(vocab)).sum(1),
            accompaniment=np.full(len(self), 3 * WINDOW_STEPS, dtype=np.int64),
        )
        self.oov = int((self.tokens == len(vocab)).sum())
        off = np.any(z[:, :, 2:] != empty[2:], axis=2) & (pair == rest)
        print(
            path.stem,
            len(self),
            "windows,",
            len(vocab),
            "melody tokens,",
            self.oov,
            "unknown,",
            int(off.sum()),
            "accompaniment-only positions",
            flush=True,
        )

    def __len__(self):
        return len(self.record)

    def batch(self, ids):
        return tuple(
            torch.as_tensor(a[ids], device=DEVICE, dtype=torch.long)
            for a in (self.tokens, self.codes, self.labels)
        )

    def fixed(self, cfg):
        return sample_ids(self.record, cfg["validation_clips"], cfg["seed"])


def windows(bank, ids):
    """Gather eight consecutive blocks and index notes on one 256-step timeline."""
    x, ptr, continuous, _, starts = bank.timeline()
    blocks = continuous[starts[ids, None] + np.arange(BLOCKS)]
    length = (ptr[blocks + 1] - ptr[blocks]).ravel()
    pos = np.cumsum(np.r_[0, length])
    index = np.arange(pos[-1]) + np.repeat(ptr[blocks.ravel()] - pos[:-1], length)
    events = x[index].astype(np.int64)
    events[:, 0] += np.repeat(np.arange(len(length)) % BLOCKS * 32, length)
    return events, pos[::BLOCKS]


def pack(events, ptr, keep):
    # Slot 0 is the lead, even when empty. Lower slots contain all other notes.
    b = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))
    t, p, d = events.T
    idx = b * WINDOW_STEPS + t
    if len(np.unique(idx[keep])) != int(keep.sum()):
        raise ValueError("Multiple lead attacks at one step")
    rank = np.zeros(len(t), dtype=int)
    lower = idx[~keep]
    if len(lower):
        j = np.flatnonzero(np.r_[True, lower[1:] != lower[:-1]])
        size = np.diff(np.r_[j, len(lower)])
        if size.max() > 21:
            raise ValueError("More than 21 accompaniment notes at one step")
        rank[~keep] = np.arange(len(lower)) + 1 - np.repeat(j, size)
    buf = np.zeros((len(ptr) - 1, WINDOW_STEPS, 22, 2), dtype=np.uint8)
    buf[b, t, rank, 0] = p - 20
    buf[b, t, rank, 1] = d
    if np.count_nonzero(buf[..., 0]) != len(events):
        raise ValueError("Note assignment is not lossless")
    return buf


def build(path, bank, codec, cfg, trees):
    from numba import get_num_threads, set_num_threads

    set_num_threads(min(10, get_num_threads()))
    path.parent.mkdir(parents=True, exist_ok=True)
    _, starts = bank.windows
    codes = np.empty((len(starts), WINDOW_STEPS, 5), dtype=np.int16)
    pitch = np.zeros((len(starts), WINDOW_STEPS), dtype=np.uint8)
    # Keep each window intact because voice assignments depend on surrounding notes.
    for start in range(0, len(starts), 128):
        stop = min(start + 128, len(starts))
        events, ptr = windows(bank, np.arange(start, stop))
        selected = voice.select_batch(events, ptr, trees)
        buf = pack(events, ptr, selected)
        codes[start:stop] = encode(codec, buf, cfg)
        pitch[start:stop] = buf[:, :, 0, 0]
        if stop % 2048 == 0 or stop == len(starts):
            print(path.stem, stop, "/", len(starts), "windows encoded", flush=True)
    atomic_npz(path, codes=codes, pitch=pitch)


def load_banks(run, grids, codec, cfg, trees):
    """Each run owns its encoded windows. Only train determines the vocabulary."""
    empty = encode(codec, np.zeros((1, WINDOW_STEPS, 22, 2), np.uint8), cfg)[0, 0]
    banks = []
    vocab = None
    for split, grid in zip(("train", "validation"), grids):
        path = run / "codes" / f"{split}.npz"
        if not path.exists():
            build(path, grid, codec, cfg, trees)
        bank = CodeBank(path, grid, empty, vocab)
        banks.append(bank)
        vocab = bank.vocab
    return banks

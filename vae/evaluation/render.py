"""Decode the two code streams and export 30-second MIDI files."""

import csv

import numpy as np
import torch

from vae.data.midi import write_midi
from vae.data.voices import select_batch
from vae.evaluation.reconstruction import join
from vae.models.codec import combine, unroll
from vae.runtime import amp
from vae.settings import BLOCKS


@torch.inference_mode()
def render(codec, mel, acc, labels, empty, cfg, solo=False):
    # Both priors span eight blocks. The original decoder's receptive field is one block.
    m, a = mel.reshape(-1, 32, 2), acc.reshape(-1, 32, 3)
    y = labels.repeat_interleave(BLOCKS)
    parts = []
    for j in range(0, len(m), cfg["batch"]):
        sl = slice(j, j + cfg["batch"])
        with amp(cfg):
            parts.append(codec.decode((m[sl], a[sl]), y[sl]).cpu())
    raw = torch.cat(parts)
    # Each stream controls its own rest. Neither stream suppresses the other.
    raw[:, :, :1][m.eq(empty[:2]).all(-1).cpu()] = 0
    raw[:, :, 1:][a.eq(empty[2:]).all(-1).cpu()] = 0
    roles = unroll(raw)
    lead = join(roles["melody"])
    return (lead if solo else join(combine(roles))), join(roles["accompaniment"]), lead


def selected(scores, trees):
    events = np.concatenate(scores).astype(np.int64)
    ptr = np.cumsum([0] + [len(x) for x in scores])
    keep = select_batch(events, ptr, trees)
    return [x[keep[ptr[i] : ptr[i + 1]]] for i, x in enumerate(scores)]


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def export(folder, names, streams, mel, acc, labels, pedal):
    for stream, clips in streams.items():
        path = folder / stream
        path.mkdir()
        for name, score, states in zip(names, clips, pedal):
            write_midi(path / (name + ".mid"), score, states if stream == "piano" else None)
    np.savez_compressed(
        folder / "codes.npz",
        melody=mel.cpu().numpy(),
        accompaniment=acc.cpu().numpy(),
        labels=labels.cpu().numpy(),
        pedal=pedal,
    )

"""Piano features for sustain prediction. No CC64 information enters the inputs."""

import numpy as np
import torch

from vae.data.encoding import windows
from vae.data.maestro import sample_ids
from vae.runtime import DEVICE
from vae.settings import BLOCKS

# The MIDI export uses 240 sixteenth-note positions at 120 BPM.
STEPS = 240


def piano_roll(events, offsets):
    """Return separate channels for newly struck keys and keys held by the fingers."""
    batch = len(offsets) - 1
    rows = np.repeat(np.arange(batch), np.diff(offsets))
    t, pitch, duration = events.astype(np.int64, copy=False).T
    valid = t < STEPS
    rows, t, keys = rows[valid], t[valid], pitch[valid] - 21
    end = np.minimum(STEPS, t + duration[valid])
    attacks = np.zeros((batch, STEPS, 88), dtype=bool)
    attacks[rows, t, keys] = True
    changes = np.zeros((batch, STEPS + 1, 88), dtype=np.int16)
    np.add.at(changes, (rows, t, keys), 1)
    np.add.at(changes, (rows, end, keys), -1)
    held = np.cumsum(changes[:, :STEPS], axis=1, dtype=np.int16) > 0
    return torch.as_tensor(
        np.concatenate((attacks, held), axis=-1), device=DEVICE, dtype=torch.float32
    )


def generated_roll(scores):
    offsets = np.cumsum([0] + [len(clip) for clip in scores])
    return piano_roll(np.concatenate(scores), offsets)


class PedalWindows:
    """Read the original piano notes and separate CC64 targets from MAESTRO grids."""

    def __init__(self, grid):
        self.grid = grid
        self.record, starts = grid.windows
        self.labels = grid.window_labels
        blocks = grid.continuous[starts[:, None] + np.arange(BLOCKS)]
        self.pedal = grid.pedal[blocks].reshape(len(starts), -1)[:, :STEPS]

    def __len__(self):
        return len(self.record)

    def fixed(self, cfg):
        return sample_ids(self.record, cfg["validation_clips"], cfg["seed"])

    def batch(self, indices):
        events, offsets = windows(self.grid, indices)
        labels = torch.as_tensor(self.labels[indices], device=DEVICE, dtype=torch.long)
        return piano_roll(events, offsets), labels

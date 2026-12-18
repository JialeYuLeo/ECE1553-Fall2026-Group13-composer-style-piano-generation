"""Independent sustain state and transition prediction on the sixteenth-note grid."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from vae.settings import LABELS

# Signed change + 1 maps down -> up, unchanged, up -> down to these indices.
RELEASE, HOLD, PRESS = range(3)
LIGHT = 0.25  # Inference only. Training weights are set separately in config.json.


def action_weights(train):
    """Balance the three actions under the priors' equal-composer window sampler."""
    actions = np.diff(train.pedal.astype(np.int8), axis=1) + 1
    frequencies = []
    for label in range(len(LABELS)):
        group = actions[train.labels == label]
        frequencies.append(np.bincount(group.ravel(), minlength=3) / group.size)
    # Unit expected weight keeps the scale of the action loss independent of imbalance.
    frequency = np.mean(frequencies, axis=0)
    return torch.tensor(1 / (3 * frequency), dtype=torch.float32)


class PedalPredictor(nn.Module):
    """Read the complete note sequence and predict sustain without modifying any notes."""

    def __init__(self, hidden, train=None):
        super().__init__()
        # Inference restores this buffer from the checkpoint without reading MAESTRO.
        weights = torch.ones(3) if train is None else action_weights(train)
        self.register_buffer("action_weights", weights)
        self.gru = nn.GRU(2 * 88 + len(LABELS), hidden, batch_first=True, bidirectional=True)
        self.state = nn.Linear(2 * hidden, 1)
        self.action = nn.Linear(4 * hidden, 3)

    def forward(self, roll, labels):
        composer = F.one_hot(labels, len(LABELS)).float()
        style = composer[:, None, :].expand(-1, roll.size(1), -1)
        h, _ = self.gru(torch.cat((roll, style), dim=-1))
        pairs = torch.cat((h[:, :-1], h[:, 1:]), dim=-1)
        return self.state(h).squeeze(-1), self.action(pairs)


def pedal_losses(state, actions, down, weights):
    """Mean loss per window, with no action target on the first frame."""
    target = down.long().diff(dim=1) + 1
    bce = F.binary_cross_entropy_with_logits(state.float(), down.float(), reduction="none")
    ce = F.cross_entropy(actions.float().transpose(1, 2), target, weight=weights, reduction="none")
    return bce.mean(1), ce.mean(1)


def decode_pedal(state, actions):
    """Find the best legal up/down path with Viterbi, using both heads' logits."""
    # Adding logits is equivalent to adding log probabilities up to path-independent terms.
    down = state.detach().float().cpu().numpy()
    transitions = actions.detach().float().cpu().numpy()
    batch, steps = down.shape
    # Rows are previous states and columns are next states (up, down).
    allowed = np.array([[HOLD, PRESS], [RELEASE, HOLD]])
    scores = np.stack([np.zeros(batch), down[:, 0]], axis=1)
    parent = np.empty((batch, steps, 2), dtype=np.int8)
    for t in range(1, steps):
        candidates = scores[:, :, None] + transitions[:, t - 1, allowed]
        parent[:, t] = candidates.argmax(axis=1)
        scores = candidates.max(axis=1)
        scores[:, 1] += down[:, t]

    path = np.empty((batch, steps), dtype=np.int8)
    path[:, -1] = scores.argmax(axis=1)
    rows = np.arange(batch)
    for t in range(steps - 1, 0, -1):
        path[:, t - 1] = parent[rows, t, path[:, t]]
    return path.astype(bool)


@torch.inference_mode()
def predict_sustain(model, scores, labels):
    """Read the final notes and add sustain without changing a single note."""
    from vae.data.roll import generated_roll

    state, actions = model(generated_roll(scores), labels)
    return decode_pedal(state, LIGHT * actions)

"""Shared note sampling for export and evaluation."""

from dataclasses import dataclass

import numpy as np
import torch

from vae.evaluation.render import render
from vae.models.codec import PianoVQ
from vae.models.priors import AccompanimentGRU, MelodyPrior, draw
from vae.runtime import DEVICE
from vae.settings import LABELS, WINDOW_STEPS


# Tilt only the probability of the full empty accompaniment triple.
# At a matching prefix, reweight its empty next symbol using the probability
# of an all-empty suffix. All nonempty triples retain their relative odds.
@torch.inference_mode()
def sample_codes(model, melody, labels, seed, bias):
    """Keep the melody and favor the complete accompaniment rest code."""
    k = model.codes.num_embeddings - 1  # BOS
    rng = torch.Generator(device=labels.device).manual_seed(seed)
    condition = model.condition(melody, labels)
    previous = labels.new_full((len(labels), 3), k)
    state, result = None, []
    rest = model.empty[2:].expand(len(labels), 3)
    bos = torch.full_like(labels, k)
    forced = torch.cat((bos[:, None], rest[:, :2]), 1)
    inputs = torch.cat((model.codes(forced), model.slot.weight.expand(len(labels), -1, -1)), -1)
    for i in range(melody.size(1)):
        context, state = model.history(previous[:, None], condition[:, i : i + 1], state)
        h = model.initial(context[:, 0]).tanh().unsqueeze(0)
        z, _ = model.local(inputs, h)
        rest_probs = model.head(z).softmax(-1).gather(-1, rest[:, :, None]).squeeze(-1)
        suffix = torch.stack(
            (
                rest_probs[:, 1] * rest_probs[:, 2],
                rest_probs[:, 2],
                torch.ones_like(rest_probs[:, 0]),
            ),
            1,
        )
        bonus = torch.log1p(np.expm1(bias) * suffix)
        group = []
        prefix = torch.ones_like(labels, dtype=torch.bool)
        symbol = bos
        for j in range(3):
            x = torch.cat((model.codes(symbol), model.slot.weight[j].expand(len(labels), -1)), -1)
            z, h = model.local(x[:, None], h)
            logits = model.head(z[:, 0])
            logits.scatter_add_(1, rest[:, j : j + 1], (prefix * bonus[:, j])[:, None])
            symbol = draw(logits, rng)
            group.append(symbol)
            prefix = prefix & (symbol == rest[:, j])
        previous = torch.stack(group, 1)
        result.append(previous)
    return torch.stack(result, 1)


@dataclass
class Piano:
    cfg: dict
    codec: PianoVQ
    melody: MelodyPrior
    accompaniment: AccompanimentGRU

    @torch.inference_mode()
    def sample(self, seed):
        """Generate note events before predicting any CC64 values."""
        cfg = self.cfg
        count = cfg["samples_per_composer"]
        labels = torch.arange(len(LABELS), device=DEVICE).repeat_interleave(count)
        mel = self.melody.sample(labels, seed, top_p=cfg["top_p"])
        acc = sample_codes(
            self.accompaniment, mel, labels, seed + 1, cfg["accompaniment_rest_bias"]
        )
        empty = self.accompaniment.empty
        full, lower, lead = render(self.codec, mel, acc, labels, empty, cfg)
        silent = empty[2:].expand(len(labels), WINDOW_STEPS, 3)
        solo = render(self.codec, mel, silent, labels, empty, cfg, solo=True)[0]
        streams = dict(dry=full, lead=lead, accompaniment=lower, solo=solo)
        return streams, labels, mel, acc

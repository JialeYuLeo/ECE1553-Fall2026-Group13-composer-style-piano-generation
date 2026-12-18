"""Load each stage's best weights from one training run."""

import json
import re

import torch

from vae.models.codec import PianoVQ
from vae.models.pedal import PedalPredictor
from vae.models.priors import AccompanimentGRU, MelodyPrior
from vae.runtime import DEVICE
from vae.sampling import Piano
from vae.settings import CODEBOOK_SIZE, RUNS


def model_folder(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        raise ValueError("Use the training folder name only.")
    return RUNS / ("vae_v1" if name == "reference" else name)


def read_best(run, stage):
    return torch.load(run / stage / "best.pt", map_location="cpu", weights_only=True)


def restore(model, checkpoint):
    model.load_state_dict(checkpoint["model"])
    return model.to(DEVICE).eval().requires_grad_(False)


class TrainedModel:
    """Load all four stages without reading MAESTRO or running training."""

    def __init__(self, name):
        run = model_folder(name)
        self.name = run.name
        cfg = json.loads((run / "config.json").read_text("utf8"))
        stages = ("codec", "melody", "accompaniment", "pedal")
        best = {stage: read_best(run, stage) for stage in stages}

        # Each melody token represents two VQ codes. The vocabulary belongs to this run.
        melody = best["melody"]["model"]
        pairs = melody["base.pairs"]
        vocab = pairs[:, 0] * CODEBOOK_SIZE + pairs[:, 1]
        empty = best["accompaniment"]["model"]["empty"]
        self.piano = Piano(
            cfg=cfg,
            codec=restore(PianoVQ(cfg), best["codec"]),
            melody=restore(MelodyPrior(cfg, vocab, melody["pitch"]), best["melody"]),
            accompaniment=restore(AccompanimentGRU(cfg, empty), best["accompaniment"]),
        )
        self.pedal = restore(PedalPredictor(cfg["pedal_hidden"]), best["pedal"])
        self.steps = {stage: checkpoint["step"] for stage, checkpoint in best.items()}
        print("Loaded", self.name, "best steps", self.steps)

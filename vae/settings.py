"""Project paths, fixed musical representation and experiment configuration."""

import json
import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
RAW = Path(os.environ.get("MAESTRO_DIR", ROOT / "data/maestro-v3.0.0")).expanduser().resolve()
CACHE = ROOT / "data/processed/vae"
RUNS = ROOT / "runs/vae"
OUTPUT = ROOT / "generated/vae"

LABELS = ("bach", "beethoven", "chopin", "schubert", "other")
STEPS = 32
BLOCKS = 8
WINDOW_STEPS = BLOCKS * STEPS
CODEBOOK_SIZE = 512


def config():
    cfg = json.loads((PACKAGE / "config.json").read_text(encoding="utf8"))
    # The prior consumes two melody codes and three accompaniment codes per time step.
    return dict(
        cfg,
        labels=list(LABELS),
        codes=CODEBOOK_SIZE,
        melody_slots=2,
        accompaniment_slots=3,
        max_simultaneous=22,
    )

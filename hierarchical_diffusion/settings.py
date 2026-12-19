"""Project paths and the fixed musical representation."""

import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
RAW = Path(os.environ.get("MAESTRO_DIR", ROOT / "data/maestro-v3.0.0")).expanduser().resolve()
CACHE = ROOT / "data/processed/hierarchical_diffusion"
RUNS = ROOT / "runs/hierarchical_diffusion"
OUTPUT = ROOT / "generated/hierarchical_diffusion"
WEIGHTS = PACKAGE / "weights"

# Label 0 is the neutral label used for classifier-free guidance.
LABELS = ("neutral", "schubert", "beethoven", "chopin", "bach", "other")
COMPOSERS = LABELS[1:5]
CREDIT = {
    "Franz Schubert": 1,
    "Ludwig van Beethoven": 2,
    "Frédéric Chopin": 3,
    "Johann Sebastian Bach": 4,
}

# A clip is 16 bars of 4/4 on a sixteenth-note grid with one melody and one bass line.
# Grid symbols 0-87 start a piano key, OFF ends the note and HOLD keeps the current state.
BARS = 16
BEATS = 64
STEPS = 256
OFF, HOLD = 88, 89

# Field sizes. In every network input, -1 means "still masked".
PLAN = [7, 7, 3, 4, 2, 16]  # two chords, contour, density, ending cue, distance to a related bar
SKELETON = [89, 8]  # anchor pitch (or OFF) and its position within the half bar

# A clip always lasts 30 seconds, so every 16 BPM adds two bars.
TEMPOS = tuple(range(64, 193, 16))

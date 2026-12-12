"""Map composer names from any manifest (MAESTRO, transformer, GnM, teammates) to labels.

Team convention: bach, beethoven, chopin, schubert, other; Liszt is held out ("liszt").
"""
from __future__ import annotations

import unicodedata

NAMED = {
    "johann sebastian bach": "bach", "bach": "bach",
    "ludwig van beethoven": "beethoven", "beethoven": "beethoven",
    "frederic chopin": "chopin", "chopin": "chopin",
    "franz schubert": "schubert", "schubert": "schubert",
}
HOLDOUT = {"franz liszt": "liszt", "liszt": "liszt"}
LABELS = ["bach", "beethoven", "chopin", "schubert", "other"]


def normalize(name: str) -> str:
    d = unicodedata.normalize("NFKD", str(name))
    return " ".join("".join(c for c in d if not unicodedata.combining(c)).casefold().split())


def to_label(composer: str) -> str:
    """'Frédéric Chopin' / 'Chopin' / 'chopin' -> 'chopin'; arrangements ('A / B') and every
    other composer -> 'other'; 'None' (unconditioned) -> 'none'; Liszt (alone or in an arrangement) -> 'liszt'."""
    key = normalize(composer)
    parts = [p.strip() for p in key.split("/")]
    if any(p in HOLDOUT for p in parts):
        return "liszt"
    if len(parts) == 1 and key in NAMED:
        return NAMED[key]
    if key in ("none", "composer_none"):
        return "none"            # unconditioned samples: not scored against a composer
    return "other"

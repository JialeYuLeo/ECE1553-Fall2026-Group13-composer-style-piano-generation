"""Sample a fresh batch of piano and solo candidates for each composer."""

import torch

from vae.models.pedal import predict_sustain
from vae.settings import LABELS

CANDIDATES = 40
PER_LABEL = 20


@torch.inference_mode()
def generate(model, count=CANDIDATES, seed=1553):
    """Keep note events in memory until selection. Every call runs both priors."""
    if count < CANDIDATES:
        raise ValueError(f"Generate at least {CANDIDATES} candidates per composer.")
    candidates = {label.title(): [] for label in LABELS}
    batch = model.piano.cfg["samples_per_composer"]
    for offset in range(0, count, batch):
        batch_seed = seed + offset // batch
        streams, labels, _, _ = model.piano.sample(batch_seed)
        pedal = predict_sustain(model.pedal, streams["dry"], labels)
        for i, label in enumerate(labels.tolist()):
            group = candidates[LABELS[label].title()]
            if len(group) < count:
                group.append((streams["dry"][i], streams["solo"][i], pedal[i]))
        print(f"Seed {batch_seed} | generated {min(count, offset + batch)}/{count} per composer")
    return candidates


if __name__ == "__main__":
    from vae.export import main

    main()

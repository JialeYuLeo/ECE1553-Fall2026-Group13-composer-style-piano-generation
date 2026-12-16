"""Generate piano pieces, select the best candidates and write a Colab manifest."""

import argparse
import re

from vae.checkpoints import TrainedModel
from vae.data.midi import midi_bytes
from vae.generate import CANDIDATES, PER_LABEL, generate
from vae.selection import select
from vae.settings import ROOT

DRIVE = "/content/drive/MyDrive/ECE1553/generated"


def prepare(name=None, count=CANDIDATES, seed=1553, *, model="vae_v1"):
    if isinstance(model, str):
        model = TrainedModel(model)
    if name is None:
        name = model.name if model.name == "vae_v1" else f"vae_{model.name}"
        if seed != 1553:
            name = f"{name}_{seed}"
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        raise ValueError("Use letters, numbers, dashes or underscores for the output name.")
    if name.casefold() == "vae_v1" and model.name != "vae_v1":
        raise ValueError("vae_v1 is reserved for the original model.")

    candidates = generate(model, count, seed)
    files = {}
    rows = ["composer,midi_path,sample_id"]
    for label, group in candidates.items():
        for index in select(group, label, PER_LABEL):
            full, _, pedal = group[index]
            key = f"{label.lower()}-{index:03d}"
            files[f"{key}.mid"] = midi_bytes(full, pedal)
            rows.append(f"{label},{DRIVE}/{name}/{key}.mid,{name}-{key}")
    files["manifest.csv"] = ("\n".join(rows) + "\n").encode()

    # Check for conflicting output only after the new samples have been scored.
    dest = ROOT / "generated" / name
    dest.mkdir(exist_ok=True, parents=True)
    if any(p.name not in files or p.read_bytes() != files[p.name] for p in dest.iterdir()):
        raise FileExistsError(f"{dest} contains a different selection. Choose a new output name.")
    for filename, data in files.items():
        (dest / filename).write_bytes(data)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", help="Output label")
    parser.add_argument("--model", default="vae_v1")
    parser.add_argument("--count", default=CANDIDATES, type=int)
    parser.add_argument("--seed", default=1553, type=int)
    args = parser.parse_args()
    dest = prepare(args.run, args.count, args.seed, model=args.model)
    print("Upload folder", dest)


if __name__ == "__main__":
    main()

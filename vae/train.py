"""Train, resume, evaluate or export the same four-stage piano model."""

import argparse
import json
import sys
from pathlib import Path

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vae.checkpoints import model_folder
from vae.data.encoding import load_banks
from vae.data.fit_voices import fit as fit_voices
from vae.data.maestro import raw_grids
from vae.data.roll import PedalWindows
from vae.data.voices import read_voice
from vae.evaluation.generate import evaluate
from vae.export import prepare
from vae.generate import CANDIDATES
from vae.models.codec import PianoVQ
from vae.models.pedal import PedalPredictor
from vae.models.priors import AccompanimentGRU, make_melody
from vae.runtime import DEVICE, fresh, save
from vae.settings import CACHE, OUTPUT, RUNS, config
from vae.training.engine import run_stage


def train_run(mode, run_name=None):
    """A fresh run reads only MAESTRO and the current configuration."""
    if mode == "train":
        if run_name:
            raise ValueError("Leave the run ID empty for a fresh training run.")
        cfg = config()
        run = fresh(RUNS)
        save(run / "config.json", cfg)
    elif mode in ("resume", "evaluate"):
        if not run_name:
            raise ValueError("Use the training ID printed after RUN.")
        run = model_folder(run_name)
        if mode == "resume" and run.name.casefold() == "vae_v1":
            raise ValueError("vae_v1 has no note optimizer states. Use generate or evaluate.")
        cfg = json.loads((run / "config.json").read_text("utf8"))
    else:
        raise ValueError("Choose train, resume, evaluate or generate.")
    print("RUN", run.name, "device", DEVICE, flush=True)
    grids = raw_grids(CACHE / "grids", exclude_shared_titles=cfg["exclude_shared_titles"])
    signatures = [grid.signature for grid in grids]
    data_file = run / "data.json"
    if data_file.exists():
        if signatures != json.loads(data_file.read_text("utf8")):
            raise ValueError("MAESTRO changed since this run.")
    else:
        save(data_file, signatures)

    evaluate_only = mode == "evaluate"
    voice_file = run / "voice.npz"
    if not evaluate_only and not voice_file.exists():
        fit_voices(grids[0], cfg, voice_file)
    trees = read_voice(voice_file)
    best = {}

    def stage(name, model, data):
        selected, best[name] = run_stage(run, name, model, *data, cfg, evaluate_only)
        return selected

    torch.manual_seed(cfg["seed"])
    codec = stage("codec", PianoVQ(cfg), grids)
    banks = load_banks(run, grids, codec, cfg, trees)
    torch.manual_seed(cfg["seed"] + 2)
    accompaniment = stage("accompaniment", AccompanimentGRU(cfg, banks[0].empty), banks)
    melody = stage("melody", make_melody(cfg, banks[0]), banks)

    # CC64 targets never enter the note models. The pedal GRU uses real notes.
    pedal_data = tuple(PedalWindows(grid) for grid in grids)
    torch.manual_seed(cfg["seed"])
    pedal = stage("pedal", PedalPredictor(cfg["pedal_hidden"], pedal_data[0]), pedal_data)

    if evaluate_only:
        return evaluate(
            OUTPUT / run.name, cfg, codec, melody, accompaniment, pedal, *banks, trees, best
        )

    save(run / "best.json", best)
    print("Model ready", run.name, flush=True)
    return run


def main(mode="generate", run_name=None, output=None, count=CANDIDATES, seed=1553):
    if mode == "evaluate":
        return train_run(mode, run_name)
    if mode != "generate":
        run_name = train_run(mode, run_name).name
    folder = prepare(output, count, seed, model=run_name or "vae_v1")
    print("Upload folder", folder)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "resume", "generate", "evaluate"])
    parser.add_argument("--run", help="Training ID or vae_v1 for the original export")
    parser.add_argument("--output", help="New folder label for the MIDI export")
    parser.add_argument("--count", type=int, default=CANDIDATES)
    parser.add_argument("--seed", type=int, default=1553)
    args = parser.parse_args()
    main(args.mode, args.run, args.output, args.count, args.seed)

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
    # 0. Run setup. A new run saves its own configuration. Resume and evaluation
    # read the saved configuration so later edits to config.json do not affect it.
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

    # 1. Preprocessing (data/maestro.py). Exclude Liszt and quantize each
    # 8-beat clip into 32 steps. grids[0] is training data, grids[1] is validation.
    grids = raw_grids(CACHE / "grids", exclude_shared_titles=cfg["exclude_shared_titles"])
    # Check that the recordings and split assignments still match this run.
    signatures = [grid.signature for grid in grids]
    data_file = run / "data.json"
    if data_file.exists():
        if signatures != json.loads(data_file.read_text("utf8")):
            raise ValueError("MAESTRO changed since this run.")
    else:
        save(data_file, signatures)

    # 2. Voice separation (data/fit_voices.py). Fit the tree models on training
    # data only. Step 4 uses them to identify the lead line in longer windows.
    evaluate_only = mode == "evaluate"
    voice_file = run / "voice.npz"
    if not evaluate_only and not voice_file.exists():
        fit_voices(grids[0], cfg, voice_file)
    trees = read_voice(voice_file)
    best = {}

    # Shared training loop (training/engine.py). Each stage has its own optimizer.
    # Resume uses last.pt. The returned model is frozen at its best validation step.
    def stage(name, model, data):
        selected, best[name] = run_stage(run, name, model, *data, cfg, evaluate_only)
        return selected

    # 3. Dual-stream VQ-VAE (models/codec.py). The highest note at each onset
    # is the lead target here. Learn two codebooks and reconstruct pitch and duration.
    torch.manual_seed(cfg["seed"])
    codec = stage("codec", PianoVQ(cfg), grids)

    # 4. Prior targets (data/encoding.py). Separate the voices and encode them
    # with the frozen codec. Each 256-step window has 2 melody codes and
    # 3 accompaniment codes per step. Only training windows define the vocabulary.
    banks = load_banks(run, grids, codec, cfg, trees)

    # 5. Accompaniment prior (models/priors.py). The GRUs predict accompaniment
    # codes given the composer and real melody codes from step 4. This lets us
    # train accompaniment before the melody prior exists.
    torch.manual_seed(cfg["seed"] + 2)
    accompaniment = stage("accompaniment", AccompanimentGRU(cfg, banks[0].empty), banks)

    # 6. Melody prior (models/priors.py). The GRU and phrase memory predict
    # the next melody token. models/style.py adds a composer loss on pitched attacks.
    melody = stage("melody", make_melody(cfg, banks[0]), banks)

    # 7. Independent pedal predictor (models/pedal.py). Use real note attacks,
    # held keys and the composer label to predict CC64 states and transitions.
    # Pedal targets never enter the codec or either prior.
    pedal_data = tuple(PedalWindows(grid) for grid in grids)
    torch.manual_seed(cfg["seed"])
    pedal = stage("pedal", PedalPredictor(cfg["pedal_hidden"], pedal_data[0]), pedal_data)

    # Evaluation loads the four best checkpoints without fitting them and
    # reports validation metrics and statistics for generated pieces.
    if evaluate_only:
        return evaluate(
            OUTPUT / run.name, cfg, codec, melody, accompaniment, pedal, *banks, trees, best
        )

    # Save the selected steps and metrics. Each stage keeps its own best.pt.
    save(run / "best.json", best)
    print("Model ready", run.name, flush=True)
    return run


def main(mode="generate", run_name=None, output=None, count=CANDIDATES, seed=1553):
    if mode == "evaluate":
        return train_run(mode, run_name)
    if mode != "generate":
        run_name = train_run(mode, run_name).name
    # Generation reverses the prior order. Sample melody first, condition the
    # accompaniment on it, decode notes, add pedal and select 20 pieces per label.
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

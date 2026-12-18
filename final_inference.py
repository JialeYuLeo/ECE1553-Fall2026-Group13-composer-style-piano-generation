"""Generate and resume matched 30-second MIDI inference runs."""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import mido
import pretty_midi

TARGET_SECONDS = 30.0

def seconds_to_tick(mid, seconds):
    # Follow the same merged event order and tempo changes used by Mido playback.
    tick, elapsed, tempo = 0, 0.0, 500000
    for msg in mido.merge_tracks(mid.tracks):
        delta = mido.tick2second(msg.time, mid.ticks_per_beat, tempo)
        if elapsed + delta >= seconds:
            return tick + round(mido.second2tick(seconds - elapsed, mid.ticks_per_beat, tempo))
        elapsed += delta
        tick += msg.time
        if msg.type == "set_tempo":
            tempo = msg.tempo
    return tick + round(mido.second2tick(seconds - elapsed, mid.ticks_per_beat, tempo))

def trim_30s(path):
    path = Path(path)
    mid = mido.MidiFile(str(path))
    pm = pretty_midi.PrettyMIDI(str(path))
    note_ends = [n.end for inst in pm.instruments for n in inst.notes]
    if note_ends and math.isclose(mid.length, TARGET_SECONDS, abs_tol=0.0001) and max(note_ends) >= TARGET_SECONDS - 0.001:
        return  # A previously accepted sample can be recovered without rewriting it.
    if not note_ends or max(note_ends) < TARGET_SECONDS - 1e-6:
        raise ValueError(f"{path.name} is shorter than 30 seconds; not padding silence.")
    if mid.type == 2 or mid.ticks_per_beat <= 0:
        raise ValueError(f"Unsupported MIDI timing format: {path.name}")
    # Increase tick resolution while preserving the original tempo and timing.
    scale = min(100, 32767 // mid.ticks_per_beat)
    if scale > 1:
        for track in mid.tracks:
            for msg in track:
                msg.time *= scale
        mid.ticks_per_beat *= scale
    cutoff = seconds_to_tick(mid, TARGET_SECONDS)
    cropped = mido.MidiFile(type=mid.type, ticks_per_beat=mid.ticks_per_beat)
    for track in mid.tracks:
        out = mido.MidiTrack()
        absolute, written = 0, 0
        active = {}
        pedals = set()
        for msg in track:
            absolute += msg.time
            if absolute >= cutoff:
                break
            if msg.type == "end_of_track":
                continue
            out.append(msg.copy(time=absolute - written))
            written = absolute
            if not msg.is_meta:
                if msg.type == "note_on" and msg.velocity > 0:
                    key = (msg.channel, msg.note)
                    active[key] = active.get(key, 0) + 1
                elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                    key = (msg.channel, msg.note)
                    active[key] = max(0, active.get(key, 0) - 1)
                elif msg.type == "control_change" and msg.control == 64:
                    if msg.value >= 64: pedals.add(msg.channel)
                    else: pedals.discard(msg.channel)
        # Release notes and sustain at the cutoff, then end every track there.
        remaining = cutoff - written
        for (channel, note), count in active.items():
            for _ in range(count):
                out.append(mido.Message("note_off", channel=channel, note=note, velocity=0, time=remaining))
                remaining = 0
        for channel in sorted(pedals):
            out.append(mido.Message("control_change", channel=channel, control=64, value=0, time=remaining))
            remaining = 0
        out.append(mido.MetaMessage("end_of_track", time=remaining))
        cropped.tracks.append(out)
    # Validate in memory so a failed candidate never overwrites its source.
    buf = io.BytesIO()
    cropped.save(file=buf)
    data = buf.getvalue()
    duration = mido.MidiFile(file=io.BytesIO(data)).length
    if not math.isclose(duration, TARGET_SECONDS, abs_tol=0.0001):
        raise ValueError(f"Could not trim to 30s (got {duration:.6f}s): {path.name}")
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".mid", delete=False) as f:
        temp = Path(f.name)
        f.write(data)
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)

COMPOSERS = ("Bach", "Beethoven", "Chopin")
MODELS = ("gnm_baseline", "tf_base", "tf_base_expressive",
          "tf_base_expressive_k4", "tf_base_expressive_p4")


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def valid_clip(path):
    try:
        pm = pretty_midi.PrettyMIDI(str(path))
        return (math.isclose(mido.MidiFile(str(path)).length, TARGET_SECONDS, abs_tol=0.0001)
                and sum(len(i.notes) for i in pm.instruments) >= 20)
    except Exception:
        return False


def write_manifest(out, rows):
    fields = list(rows[0]) if rows else []
    if not fields:
        return
    tmp = out / "manifest.tmp"
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out / "manifest.csv")


def gnm_sample(args, composer, seed, path):
    # Seed the upstream process before invoking its unchanged entry point.
    launcher = (
        "import random, numpy as np, torch, runpy, sys; "
        "seed=int(sys.argv.pop(1)); random.seed(seed); np.random.seed(seed); "
        "torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); "
        "sys.argv[0]='inference_score.py'; "
        "runpy.run_path('inference_score.py', run_name='__main__')"
    )
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [sys.executable, "-c", launcher, str(seed),
               "--configuration", str(Path(args.gnm_config).resolve()),
               "--representation", "remi", "--output_dir", tmp,
               "--pieces", "1", "--composer", composer.lower()]
        subprocess.run(cmd, cwd=args.gnm_repo, check=True)
        files = sorted(Path(tmp).rglob("*.mid"))
        if not files:
            raise ValueError("GnM produced no MIDI")
        shutil.copyfile(files[0], path)


def make_transformer(args):
    import numpy as np
    import torch
    from miditok import REMI
    from transformer.data import LabelMap
    from transformer.generate import generate, PromptBank, continuation_start
    from transformer.model import load_checkpoint

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(args.ckpt, map_location="cpu")
    model.to(device).eval()
    labels = LabelMap.from_dict(ckpt["labels"])
    tokenizer = REMI(params=Path(args.tokenizer))
    bar = tokenizer.vocab["Bar_None"]
    banned = [tokenizer.vocab[t] for t in tokenizer.special_tokens if t in tokenizer.vocab]
    k = 4 if args.model.endswith("_k4") else 1
    prompted = args.model.endswith("_p4")
    bank = None
    if prompted:
        bank = PromptBank(args.data_root, "validation", labels, bar, 4, args.processed_dir)

    def sample(composer, seed, path):
        label = labels.index(composer)
        prompt = None
        info = {"prompt_source": "", "prompt_start_bar": ""}
        if prompted:
            source, start, prompt, _ = bank.sample(label, 4, model.cfg.context // 2,
                                                   np.random.default_rng(seed))
            info.update(prompt_source=source, prompt_start_bar=start)
        gen = torch.Generator(device=device).manual_seed(seed)
        sid = torch.full((k,), label, dtype=torch.long, device=device)
        result = generate(model, sid, bar_id=bar, n_bars=args.bars,
                          guidance=1.0, temperature=args.temperature,
                          top_p=args.top_p, banned_ids=banned,
                          max_tokens=args.max_tokens, generator=gen,
                          prompt=prompt, return_scores=k > 1)
        seqs, scores = result if k > 1 else (result, None)
        best = int(np.argmax(scores["llr_sum"])) if k > 1 else 0
        info["candidate_index"] = best
        info["candidate_llr_sum"] = float(scores["llr_sum"][best]) if scores else ""
        ids = seqs[best]
        if prompt:
            ids = ids[continuation_start(ids, len(prompt), bar):]
        if not ids:
            raise ValueError("Empty continuation")
        tokenizer.decode(ids).dump_midi(str(path))
        return info
    return sample


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--out", required=True, help="Parent generated_final_inference directory")
    p.add_argument("--ckpt")
    p.add_argument("--tokenizer")
    p.add_argument("--gnm-repo")
    p.add_argument("--gnm-config")
    p.add_argument("--data-root", default=".")
    p.add_argument("--processed-dir", default="data/processed_expressive")
    p.add_argument("--seed", type=int, default=20261218)
    p.add_argument("--bars", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=16384)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-attempts", type=int, default=30)
    a = p.parse_args()
    if a.model == "gnm_baseline":
        if not (a.gnm_repo and a.gnm_config):
            p.error("GnM requires --gnm-repo and --gnm-config")
    elif not (a.ckpt and a.tokenizer):
        p.error("Transformer runs require --ckpt and --tokenizer")
    out = (Path(a.out) / a.model).resolve()
    midi_dir = out / "midi"
    midi_dir.mkdir(parents=True, exist_ok=True)
    config = {k: v for k, v in vars(a).items() if k != "out"}
    config["composers"] = list(COMPOSERS)
    config["n_clips"] = 20
    config_path = out / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise RuntimeError(f"Settings changed for {out}; use a new output directory.")
    atomic_json(config_path, config)
    sample = None if a.model == "gnm_baseline" else make_transformer(a)
    rows = []
    for i in range(20):
        composer = COMPOSERS[i % len(COMPOSERS)]
        sample_id = f"{a.model}_{composer.lower()}_{i:03d}"
        path = midi_dir / f"{sample_id}.mid"
        sidecar = midi_dir / f"{sample_id}.json"
        if path.exists() and sidecar.exists() and valid_clip(path):
            row = json.loads(sidecar.read_text())
        else:
            for attempt in range(a.max_attempts):
                seed = a.seed + i * a.max_attempts + attempt
                with tempfile.TemporaryDirectory() as tmp:
                    candidate = Path(tmp) / "candidate.mid"
                    try:
                        info = {"prompt_source": "", "prompt_start_bar": "",
                                "candidate_index": 0, "candidate_llr_sum": ""}
                        if sample is None:
                            gnm_sample(a, composer, seed, candidate)
                        else:
                            info = sample(composer, seed, candidate)
                        trim_30s(candidate)
                        if not valid_clip(candidate):
                            raise ValueError("Too few notes or invalid duration")
                    except (ValueError, OSError, EOFError, IndexError) as exc:
                        print(f"{sample_id} attempt {attempt + 1}: {exc}", flush=True)
                        continue
                    shutil.copyfile(candidate, path)
                row = {"sample_id": sample_id, "model": a.model, "composer": composer,
                       "midi_path": str(path), "duration_seconds": TARGET_SECONDS,
                       "seed": seed, "attempt": attempt + 1, "guidance": 1.0,
                       "candidates": 4 if a.model.endswith("_k4") else 1,
                       "prompt_bars": 4 if a.model.endswith("_p4") else 0, **info}
                atomic_json(sidecar, row)
                break
            else:
                raise RuntimeError(f"Could not produce a valid clip for {sample_id}")
        rows.append(row)
        write_manifest(out, rows)
        print(f"{a.model}: {i + 1}/20", flush=True)


if __name__ == "__main__":
    main()

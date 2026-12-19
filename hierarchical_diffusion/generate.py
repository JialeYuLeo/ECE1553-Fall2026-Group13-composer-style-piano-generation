"""Generate 30-second piano clips in the style of a composer.

One clip:       python -m hierarchical_diffusion.generate --composer chopin --seed 42 --bpm 128
Evaluation set: python -m hierarchical_diffusion.generate --evaluation-set
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from hierarchical_diffusion.checkpoints import load_model
from hierarchical_diffusion.midi import merge_notes, render_wav, write_midi
from hierarchical_diffusion.models.polyphony import sounding
from hierarchical_diffusion.sampling import sample_duets, sample_voicings
from hierarchical_diffusion.settings import COMPOSERS, OFF, OUTPUT, TEMPOS, WEIGHTS

# Tempo of each of the 20 evaluation clips per composer.
PROGRAM = (96, 112, 128, 144, 160, 176, 192, 128, 160, 144) * 2


def save_clip(path, duet, voicings, low, bpm, soundfont=None):
    write_midi(path, bpm, list(merge_notes(duet, voicings, low)))
    if soundfont:
        render_wav(path, soundfont)
    return path


def generate(model, composer, seed=42, bpm=128, out=OUTPUT, soundfont=None):
    """Sample one clip. Nothing is filtered or ranked."""
    duets, chords = sample_duets(model, [seed], composer, bpm)
    voicings, low = sample_voicings(model.polyphony, duets[0], chords[0], composer, seed)
    path = Path(out) / f"{composer}_{bpm}bpm_{seed}.mid"
    return save_clip(path, duets[0], voicings, low, bpm, soundfont)


def rejection(duet, voicings):
    """Name the reason to resample a clip for the evaluation set, or return None."""
    melody, bass = sounding(duet)
    attacks = [np.r_[0, np.flatnonzero(line < OFF), len(line)] for line in duet]
    if max(np.diff(steps).max() for steps in attacks) > 28:
        return "gap"
    if ((bass >= melody) & (bass < OFF)).mean() > 0.075:
        return "voice crossing"
    added = np.count_nonzero(voicings[:, :2], axis=1)
    chords = added + (duet[1, ::2] < OFF) >= 2
    if added.sum() < 16 or added[1::2].sum() < 3 or chords.sum() < 4:
        return "sparse"
    return None


def generate_set(model, out=OUTPUT / "evaluation", soundfont=None):
    """Generate 20 clips per composer and a manifest for the style evaluator.

    Clips with long gaps, frequent voice crossings or very few chords are drawn again.
    """
    out = Path(out)
    history, rows = [], []
    for c, composer in enumerate(COMPOSERS, 1):
        first = {}
        for bpm in sorted(set(PROGRAM)):
            numbers = [n for n, tempo in enumerate(PROGRAM, 1) if tempo == bpm]
            seeds = [1000 * c + n for n in numbers]
            duets, chords = sample_duets(model, seeds, composer, bpm)
            first.update({n: clip for n, *clip in zip(numbers, seeds, duets, chords)})
        for n, bpm in enumerate(PROGRAM, 1):
            seed, duet, chord = first[n]
            while True:
                voicings, low = sample_voicings(model.polyphony, duet, chord, composer, seed)
                reason = rejection(duet, voicings)
                history.append(
                    dict(composer=composer, index=n, bpm=bpm, seed=seed, rejected=reason)
                )
                if reason is None:
                    break
                seed += 10000
                duets, chords = sample_duets(model, [seed], composer, bpm)
                duet, chord = duets[0], chords[0]
            path = out / "midi" / composer / f"{n:02}_{bpm}bpm_{seed}.mid"
            save_clip(path, duet, voicings, low, bpm, soundfont)
            rows.append(dict(composer=composer, midi_path=path.relative_to(out).as_posix()))
        print(composer, "done", flush=True)
    (out / "seeds.json").write_text(json.dumps(history, indent=2) + "\n")
    with (out / "manifest.csv").open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=["composer", "midi_path"])
        writer.writeheader()
        writer.writerows(rows)
    return out


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--composer", choices=COMPOSERS, default="chopin")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bpm", type=int, choices=TEMPOS, default=128)
    parser.add_argument("--evaluation-set", action="store_true", help="20 clips per composer")
    parser.add_argument("--weights", type=Path, default=WEIGHTS, help="folder with checkpoints")
    parser.add_argument("--out", type=Path, help="output folder")
    parser.add_argument("--soundfont", type=Path, help="also render WAV with this .sf2 file")
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = load_model(args.weights)
    if args.evaluation_set:
        path = generate_set(model, args.out or OUTPUT / "evaluation", args.soundfont)
    else:
        path = generate(
            model, args.composer, args.seed, args.bpm, args.out or OUTPUT, args.soundfont
        )
    print("Saved", path)


if __name__ == "__main__":
    main()

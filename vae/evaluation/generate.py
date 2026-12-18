"""Sample piano pieces with paired composer seeds and report validation results."""

import numpy as np
import torch

from vae.data.roll import PedalWindows
from vae.data.sampling import references
from vae.evaluation import metrics
from vae.evaluation.render import export, selected, write_table
from vae.models.pedal import LIGHT, predict_sustain
from vae.models.style import monitor
from vae.runtime import fresh, save
from vae.sampling import Piano
from vae.settings import LABELS
from vae.training.validation import pedal_stats, predict_pedal, prior_stats


@torch.inference_mode()
def generate(piano, predictor, trees, seed, centers, output=None):
    count = piano.cfg["samples_per_composer"]
    names = [f"{s}-{i:03d}" for s in LABELS for i in range(count)]
    streams, labels, mel, acc = piano.sample(seed)
    full, solo = streams["dry"], streams["solo"]
    pedal = predict_sustain(predictor, full, labels)
    if output is not None:
        export(output, names, dict(piano=full, **streams), mel, acc, labels, pedal)
    counts = metrics.generated_counts(full, streams["accompaniment"], streams["lead"])
    rows = []
    for stream, lines in (("solo", solo), ("piano", selected(full, trees))):
        for i, (name, line) in enumerate(zip(names, lines)):
            lead, low, total, shared = map(int, counts[i])
            rows.append(
                dict(
                    stream=stream,
                    seed=seed,
                    sample=name,
                    composer=LABELS[i // count],
                    lead_notes=lead,
                    lower_notes=low,
                    interval_guess=int(
                        metrics.predict(metrics.profile(line[:, 1]), centers).item()
                    ),
                    pedal_down=float(pedal[i, :240].mean()),
                    pedal_changes=int(np.count_nonzero(np.diff(pedal[i, :240]))),
                    full_notes=total,
                    shared_notes=shared,
                    **metrics.phrase_stats(line),
                )
            )
    return rows


@torch.inference_mode()
def evaluate(parent, cfg, codec, melody, accompaniment, predictor, train, validation, trees, best):
    """Save MIDI from seed one and aggregate diagnostics over five seeds."""
    out = fresh(parent)
    seeds = list(range(cfg["seed"], cfg["seed"] + 5))
    refs = references(train, validation, cfg)
    centers = metrics.interval_centers(train)
    guesses = metrics.predict(metrics.profiles(validation), centers)
    np.save(out / "interval-centers.npy", centers)

    windows = PedalWindows(validation.source)
    state, actions = predict_pedal(predictor, windows, np.arange(len(windows)), cfg)
    pedal_scores = pedal_stats(state, actions, windows.pedal, predictor.action_weights, LIGHT)
    print(
        f"Full validation pedal change F1 {pedal_scores['change_f1']:.2%}  "
        f"release F1 {pedal_scores['release_f1']:.2%}",
        flush=True,
    )
    scores = prior_stats("melody", melody, validation, validation.fixed(cfg), cfg)
    scores.update(monitor(melody, validation, cfg))
    probe = metrics.label_probe(melody, validation, np.arange(len(validation)), out / "labels.npz")
    probe["macro"] = {
        k: float(np.mean([probe[label][k] for label in LABELS]))
        for k in ("correct_ce", "wrong_ce", "gap", "accuracy")
    }
    print("Macro label accuracy", format(probe["macro"]["accuracy"], ".2%"), flush=True)

    sampler = Piano(cfg, codec, melody, accompaniment)
    rows = []
    for seed in seeds:
        output = out if seed == seeds[0] else None
        rows.extend(generate(sampler, predictor, trees, seed, centers, output))
        print("Generation", seed, flush=True)
    write_table(out / "phrases.csv", rows)
    density = metrics.breakdown(rows, refs)
    piano = [r for r in rows if r["stream"] == "piano"]
    pedal_summary = {}
    for index, label in enumerate(LABELS):
        group = [r for r in piano if r["composer"] == label]
        reference = windows.pedal[windows.labels == index]
        pedal_summary[label] = dict(
            generated_down=float(np.mean([r["pedal_down"] for r in group])),
            validation_down=float(reference.mean()),
            validation_changes=float(np.diff(reference, axis=1).sum(axis=1).mean()),
            changes=float(np.mean([r["pedal_changes"] for r in group])),
        )
    report = dict(
        pedal=pedal_summary,
        pedal_validation=pedal_scores,
        run=parent.name,
        config=cfg,
        best=best,
        reference=refs,
        duration_seconds=30,
        seeds=seeds,
        midi_seed=seeds[0],
        validation=scores,
        probe=probe,
        density=density,
        phrases=metrics.summarize(rows),
        interval_validation=metrics.accuracy(validation.labels, guesses),
        intervals={s: metrics.generated_profile(rows, s) for s in ("solo", "piano")},
    )
    print(
        "Mean notes in lead, accompaniment and piano",
        np.round(density["all"]["mean"], 2),
        "MAE vs validation",
        round(density["all"]["mae_validation"], 2),
        flush=True,
    )
    save(out / "report.json", report)
    return out

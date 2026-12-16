"""Measure phrase returns, density, label sensitivity and interval profiles."""

from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from vae.settings import LABELS


def recurrence(t, p):
    """Return 0..3 consecutive continuations at the first eligible return."""
    history = defaultdict(list)
    for i in range(len(t) - 4):
        if t[i] + 32 >= 240:
            break
        if t[i + 4] - t[i] > 32 or len(set(p[i : i + 5])) < 3:
            continue
        k = tuple(np.diff(p[i : i + 5]))
        src = next(
            (
                o
                for o in reversed(history[k])
                if t[i] - t[o] >= 32 and o + 7 < i and t[o + 7] - t[o] <= 32
            ),
            None,
        )
        history[k].append(i)
        if src is None:
            continue
        for h in range(3):
            j = i + 5 + h
            if j >= len(t) or t[j] - t[i] > 32 or p[j] - p[i] != p[src + 5 + h] - p[src]:
                return h
        return 3
    return None


def phrase_stats(x):
    t, p = x[:, :2].astype(int).T
    r = recurrence(t, p)
    ab = scale = mono = False
    if len(t) >= 6:
        block = np.lib.stride_tricks.sliding_window_view
        z = block(np.diff(p), 5)
        ab = np.any((z[:, 0] != 0) & (z[:, 1:] == -z[:, :-1]).all(1))
        fast = block(np.diff(t), 5).max(1) <= 2
        scale = np.any(fast & (((z >= 1) & (z <= 2)).all(1) | ((z >= -2) & (z <= -1)).all(1)))
        mono = (z == 0).all(1).any()
    return dict(
        eligible=int(r is not None),
        sixth=int((r or 0) >= 1),
        seventh=int((r or 0) >= 2),
        eighth=int(r == 3),
        abab=int(ab),
        scale=int(scale),
        mono=int(mono),
        keys=len(set(p)),
        notes=len(p),
    )


def summary(rows):
    n = sum(r["eligible"] for r in rows)
    result = dict(clips=len(rows), eligible=n)
    for k in ("sixth", "seventh", "eighth"):
        result[k] = sum(r[k] for r in rows)
        result[k + "_rate"] = result[k] / n if n else None
    for k in ("abab", "scale", "mono", "notes", "keys"):
        result[k] = float(np.mean([r[k] for r in rows]))
    return result


@torch.inference_mode()
def label_probe(model, validation, ids, path):
    # Each window is scored with all labels under identical real histories.
    rows = []
    for start in range(0, len(ids), 32):
        ix = ids[start : start + 32]
        tok, codes, labels = validation.batch(ix)
        scores = []
        for c in range(len(LABELS)):
            raw, gold = model(tok, codes, torch.full_like(labels, c))
            loss = F.cross_entropy(raw.float(), gold, reduction="none", ignore_index=-100)
            n = (gold >= 0).view(len(ix), -1).sum(1)
            scores.append(loss.view(len(ix), -1).sum(1) / n)
        rows.append(torch.stack(scores, 1).cpu().numpy())
    scores = np.concatenate(rows).astype(float)
    truth = validation.labels[ids].astype(int)
    correct = scores[np.arange(len(ids)), truth]
    wrong = (scores.sum(1) - correct) / (len(LABELS) - 1)
    guess = scores.argmin(1)
    np.savez_compressed(path, ids=ids, record=validation.record[ids], scores=scores, truth=truth)

    def measure(mask):
        return dict(
            windows=int(mask.sum()),
            correct_ce=float(correct[mask].mean()),
            wrong_ce=float(wrong[mask].mean()),
            gap=float((wrong[mask] - correct[mask]).mean()),
            accuracy=float((guess[mask] == truth[mask]).mean()),
        )

    return dict(all=measure(truth >= 0), **{s: measure(truth == c) for c, s in enumerate(LABELS)})


def summarize(rows):
    result = {}
    for stream in ("solo", "piano"):
        subset = [r for r in rows if r["stream"] == stream]
        result[stream] = {"all": summary(subset)}
        for label in LABELS:
            result[stream][label] = summary([r for r in subset if r["composer"] == label])
    return result


def generated_counts(full, lower, upper):
    cols = np.array([[len(m), len(a), len(p)] for p, a, m in zip(full, lower, upper)])
    # A coincident key at the same onset is merged in the full piano MIDI.
    shared = cols[:, 0] + cols[:, 1] - cols[:, 2]
    cols[:, 1] -= shared
    return np.column_stack((cols, shared))


def breakdown(rows, refs):
    result = {}
    for label in ("all", *LABELS):
        x = np.array(
            [
                [r["lead_notes"], r["lower_notes"], r["full_notes"]]
                for r in rows
                if r["stream"] == "piano" and (label == "all" or r["composer"] == label)
            ]
        )
        result[label] = dict(
            mean=x.mean(0).tolist(),
            sd=x.std(0).tolist(),
            silent=int((x[:, 2] == 0).sum()),
            clips=len(x),
        )
    for target, ref in refs.items():
        result["all"]["mae_" + target] = float(
            np.mean([abs(result[label]["mean"][2] - ref[label][2]) for label in LABELS])
        )
    return result


def profile(keys):
    # Full signed piano interval range. No rest, duration, register or note count feature.
    intervals = np.diff(np.asarray(keys, dtype=np.int64))
    hist = np.bincount(intervals + 87, minlength=175)
    return hist / max(1, len(intervals))


def profiles(bank):
    return np.stack([profile(x[x > 0]) for x in bank.pitch[:, :240]])


def interval_centers(train):
    x = profiles(train)
    keep = x.sum(1) > 0
    return np.sqrt(np.stack([x[keep & (train.labels == i)].mean(0) for i in range(len(LABELS))]))


def predict(x, centers):
    # Nearest Hellinger centroid. Abstain on ties and fewer than two notes.
    affinity = np.sqrt(x) @ centers.T
    unique = (affinity == affinity.max(-1, keepdims=True)).sum(-1) == 1
    return np.where(unique, affinity.argmax(-1), -1)


def accuracy(truth, guess):
    result = {}
    for i, key in enumerate(LABELS):
        x = guess[truth == i]
        result[key] = dict(
            clips=len(x),
            accuracy=float((x == i).mean()),
            abstained=int((x < 0).sum()),
            guesses=[int((x == j).sum()) for j in range(len(LABELS))],
        )
    result["macro"] = dict(accuracy=float(np.mean([s["accuracy"] for s in result.values()])))
    return result


def generated_profile(rows, stream):
    part = [r for r in rows if r["stream"] == stream]
    y = np.array([LABELS.index(r["composer"]) for r in part])
    return accuracy(y, np.array([r["interval_guess"] for r in part]))

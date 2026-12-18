"""Reconstruction metrics and canonical MIDI events."""

import numpy as np

from vae.models.codec import ROLES


def canonical(a, steps=32):
    # Match the source convention. Keep longest at a duplicate onset, clip at retrigger.
    if not len(a):
        return np.empty((0, 3), dtype=int)
    buf = np.zeros((steps, 128), dtype=int)
    t, p, d = a.T
    np.maximum.at(buf, (t, p), np.minimum(t + d, steps))
    t, p = np.nonzero(buf)
    end = buf[t, p]
    order = np.lexsort((t, p))
    i, j = order[:-1], order[1:]
    end[i] = np.where(p[i] == p[j], np.minimum(end[i], t[j]), end[i])
    return np.column_stack((t, p, end - t))


def high(a, steps):
    out = np.full(steps, 128, dtype=np.int16)
    if len(a):
        # Class 128 is reserved for silence.
        t, p, _ = a.T
        out[t] = 0
        np.maximum.at(out, t, p)
    return out


def row(a, b, steps=32):
    gold = {(t, p): d for t, p, d in a}
    hyp = {(t, p): d for t, p, d in b}
    common = gold.keys() & hyp.keys()
    ha, hb = high(a, steps), high(b, steps)
    aa, bb = ha != 128, hb != 128
    return [
        len(a),
        len(b),
        len(common),
        sum(gold[k] == hyp[k] for k in common),
        aa.sum(),
        bb.sum(),
        (aa & bb).sum(),
        ((ha == hb) & aa).sum(),
        len(b) - len(hyp),
        int(len(a) == len(b)),
    ]


def summarize(rows):
    n, m, c, d, u, v, t, h, duplicates, lengths = map(int, np.sum(rows, axis=0))
    return dict(
        clips=len(rows),
        true_notes=n,
        predicted_notes=m,
        onset_f1=2 * c / max(n + m, 1),
        note_f1=2 * d / max(n + m, 1),
        top_f1=2 * h / max(u + v, 1),
        timing_f1=2 * t / max(u + v, 1),
        duplicate_events=duplicates,
        length_accuracy=lengths / len(rows),
    )


def usage(hist):
    p = hist[hist > 0].astype(float)
    p /= max(1, p.sum())
    return dict(
        active_codes=len(p),
        tokens=int(hist.sum()),
        perplexity=float(np.exp(-np.sum(p * np.log(p)))) if len(p) else 0.0,
    )


def join(blocks):
    result = []
    for start in range(0, len(blocks), 8):
        parts = [canonical(a) + [i * 32, 0, 0] for i, a in enumerate(blocks[start : start + 8])]
        score = np.concatenate(parts)
        score = score[score[:, 0] < 240]
        score[:, 2] = np.minimum(score[:, 2], 240 - score[:, 0])
        result.append(score)
    return result


def score(real, pred, steps=32):
    return summarize([row(a, b, steps) for a, b in zip(real, pred)])


def code_usage(ids, cfg):
    return {
        role: usage(np.bincount(a.ravel(), minlength=cfg["codes"])) for role, a in zip(ROLES, ids)
    }

"""Rank generated note events using the original vae_v1 selection criteria."""

from collections import Counter
from itertools import combinations, groupby

import numpy as np

from vae.evaluation.metrics import phrase_stats


def longest(mask):
    return max((sum(group) for value, group in groupby(mask) if value), default=0)


def repeats(values, width):
    patterns = Counter(tuple(values[i : i + width]) for i in range(len(values) - width + 1))
    return max(patterns.values(), default=0)


def section_links(time, pitch):
    """Count shared five-note contours across four equal sections."""
    sections = []
    for start in range(0, 240, 60):
        p = pitch[(time >= start) & (time < start + 60)]
        sections.append({
            tuple(np.diff(p[i : i + 5]))
            for i in range(len(p) - 4)
            if len(set(p[i : i + 5])) >= 3
        })
    return sum(len(a & b) for a, b in combinations(sections, 2))


def sustain_stats(full, down):
    sounding = np.zeros((240, 88), dtype=bool)
    for start, key, duration in full:
        end = start + duration
        while end < 240 and down[end]:
            end += 1
        sounding[start:end, key - 21] = True
    adjacent = (sounding[:, 1:] & sounding[:, :-1]).sum(axis=1)
    return longest(down), adjacent.mean(), sounding.sum(axis=1).mean()


def score(full, melody, pedal):
    """Events are (onset, pitch, duration) on the 240-cell output grid."""
    n, m = len(full), len(melody)
    if not n or m < 2:
        return None

    time, pitch, _ = melody.T
    intervals, gaps = np.diff(pitch), np.diff(time)
    first, end = full[0, 0], 240 - (full[:, 0] + full[:, 2]).max()
    filled = np.histogram(time, np.arange(0, 241, 60))[0].min()
    eligible = first <= 4 and end <= 4 and filled >= 5

    phrase = phrase_stats(melody)
    keys = Counter(pitch)
    freq = max(keys.values()) / m
    steps = np.mean((abs(intervals) <= 2) & (intervals != 0))
    leaps = np.mean(abs(intervals) >= 12)
    alternating = (intervals[1:] == -intervals[:-1]) & (intervals[1:] != 0)
    prob = np.unique(gaps, return_counts=True)[1] / len(gaps)
    entropy = -np.sum(prob * np.log2(prob))
    pedal, adjacent, held = sustain_stats(full, pedal)

    # Preserve the original order and rounding before the final gap and scale penalties.
    value = (
        1.35 * phrase["eighth"] + 0.6 * phrase["sixth"] + 0.45 * phrase["eligible"]
        + min(1.1, section_links(time, pitch) * 0.21)
    )
    value += min(1.2, entropy - 0.7) + min(0.9, steps * 1.8)
    value -= (
        max(0, first - 3) * 0.25 + max(0, end - 4) * 0.15
        + max(0, 6 - filled) * 0.65 + max(0, gaps.max() - 18) * 0.07
    )
    value -= (
        max(0, longest(intervals == 0) - 2) * 0.65 + max(0, longest(alternating) - 2) * 0.6
        + max(0, repeats(intervals, 5) - 5) * 0.25 + max(0, freq - 0.145) * 16
    )
    value -= (
        max(0, longest(gaps == 1) - 11) * 0.09 + max(0, repeats(gaps, 6) / m - 0.13) * 5
        + max(0, leaps - 0.04) * 15 + max(0, np.ptp(pitch) - 38) * 0.06
    )
    value -= max(0, pedal - 40) * 0.025 + max(0, adjacent - 0.5) * 0.53 + max(0, held - 6) * 0.18
    value -= (
        max(0, m - 130) * 0.024 + max(0, 65 - m) * 0.04
        + max(0, n - 330) * 0.013 + max(0, 40 - (n - m)) * 0.065
    )
    value -= (
        max(0, 15 - len(keys)) * 0.22 + max(0, 55 - pitch.mean()) * 0.06
        + max(0, pitch.mean() - 80) * 0.12
    )
    weight = round(value, 2) - max(0, gaps.max() - 16) * 0.11 - phrase["scale"] * 0.85
    return bool(eligible), float(weight)


def select(candidates, label, keep):
    ranked = []
    for index, (full, melody, pedal) in enumerate(candidates):
        result = score(full, melody, pedal)
        if result is not None:
            eligible, weight = result
            ranked.append((eligible, weight, index))
    if len(ranked) < keep:
        raise ValueError(f"Only {len(ranked)} usable {label} pieces. Increase the candidate count.")

    # Prefer coverage, then score. Use the candidate number to break ties.
    ranked.sort(key=lambda row: (not row[0], -row[1], row[2]))
    covered = sum(row[0] for row in ranked)
    print(
        f"{label}: {covered}/{len(candidates)} passed coverage, selected {keep}, "
        f"{max(0, keep - covered)} below coverage threshold."
    )
    return sorted(row[2] for row in ranked[:keep])

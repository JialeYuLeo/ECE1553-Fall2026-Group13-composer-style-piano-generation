"""Beat-tracked re-timing: put a performance on its own beats before GnM's converter.

MAESTRO files are performances written on a nominal 120 BPM, 4/4 grid, so GnM's bars and
beat positions are clock slots, not musical beats. This step estimates where the
performer's beats are and rewrites the MIDI so that every beat lands on a quarter note:

  1. note onsets -> an onset-strength curve (velocity-weighted, 100 frames/s)
  2. dynamic-programming beat tracker (librosa.beat.beat_track, Ellis 2007) on that curve
     -> beat times b_0 < b_1 < ...; between beats, time is interpolated linearly
  3. meter (3 or 4 beats per bar) and downbeat phase: the choice that maximises the
     accent (velocity, bass and long notes) on bar starts relative to other beats
  4. write a MIDI where beat k sits at k quarter notes, with tempo = median beat rate and
     the chosen time signature; then GnM's converter quantizes onto real beats.

With tempo_map=False rubato is flattened (one steady tempo). With tempo_map=True the local
tempo of every bar is kept: a set_tempo at each bar start, and info["bar_bpm"] lists them,
so per-bar tempo tokens can be added and decoded back into a tempo curve.
The meter/downbeat estimate is a heuristic: bars are approximate, beats are the performer's.
"""
from __future__ import annotations

import numpy as np

FPS = 100
TPQ = 480


def notes_in_seconds(mid):
    """(start_s, end_s, pitch, velocity, channel) for every note; honours tempo changes."""
    out, on, t = [], {}, 0.0
    for m in mid:                                   # merged tracks, delta times in seconds
        t += m.time
        if m.type == "note_on" and m.velocity > 0:
            on[(m.channel, m.note)] = (t, m.velocity)
        elif m.type == "note_off" or (m.type == "note_on" and m.velocity == 0):
            k = (m.channel, m.note)
            if k in on:
                s, v = on.pop(k)
                out.append((s, max(t, s), m.note, v, m.channel))
    for (ch, p), (s, v) in on.items():
        out.append((s, t, p, v, ch))
    out.sort()
    return out


def track_beats(notes, start_bpm=100.0, tightness=40.0):
    import librosa
    from scipy.ndimage import gaussian_filter1d
    end = max(n[1] for n in notes)
    env = np.zeros(int(end * FPS) + FPS)
    for s, _, p, v, _ in notes:
        env[int(s * FPS)] += v / 127.0
    env = gaussian_filter1d(env, 1.5)
    _, beats = librosa.beat.beat_track(onset_envelope=env, sr=FPS, hop_length=1, start_bpm=start_bpm,
                                       tightness=tightness, trim=False, units="time")
    return np.unique(np.asarray(beats, dtype=float))


def time_to_beat(t, beats):
    t = np.asarray(t, dtype=float)
    b = np.interp(t, beats, np.arange(len(beats), dtype=float))
    lo, hi = beats[1] - beats[0], beats[-1] - beats[-2]
    b = np.where(t < beats[0], (t - beats[0]) / lo, b)
    b = np.where(t > beats[-1], len(beats) - 1 + (t - beats[-1]) / hi, b)
    return b


def choose_meter(onset_beats, notes, meters=(4, 3)):
    """Accent per integer beat; pick (meter, phase) with the largest bar-start contrast."""
    n = int(np.ceil(onset_beats.max())) + 2
    acc = np.zeros(n)
    for b, (s, e, p, v, _) in zip(onset_beats, notes):
        j = int(round(b))
        if abs(b - j) < 0.15 and 0 <= j < n:
            acc[j] += v / 127.0 * (1.5 if p < 55 else 1.0) * (1.0 + min(e - s, 2.0))
    best = None
    for m in meters:
        for ph in range(m):
            down = acc[ph::m]
            rest = np.delete(acc, np.arange(ph, n, m))
            c = down.mean() - rest.mean()
            if m == 3:
                c *= 0.95                             # prefer 4/4 unless 3/4 is clearly better
            if best is None or c > best[0]:
                best = (c, m, ph)
    return best[1], best[2]


def bar_tempos(beats, shift, meter, n_bars):
    """Local BPM of each bar j, from the tracked beats it spans (beat k of the output sits
    at tracked beat k - shift). Bars outside the tracked range use the edge beat period."""
    first, last = beats[1] - beats[0], beats[-1] - beats[-2]
    n = len(beats)

    def t(k):
        if k < 0:
            return beats[0] + k * first
        if k > n - 1:
            return beats[-1] + (k - n + 1) * last
        return beats[k]
    out = []
    for j in range(n_bars):
        k0 = j * meter - shift
        dt = t(k0 + meter) - t(k0)
        out.append(float(np.clip(60.0 * meter / max(dt, 1e-3), 20.0, 400.0)))
    return out


def retime(mid, meter="auto", start_bpm=100.0, tightness=40.0, tempo_map=False):
    """Returns (new mido.MidiFile, info dict). Falls back to the input if too few beats."""
    import mido
    notes = notes_in_seconds(mid)
    info = {"retimed": False}
    if len(notes) < 16:
        return mid, info
    beats = track_beats(notes, start_bpm, tightness)
    if len(beats) < 8:
        return mid, info
    onsets = time_to_beat([n[0] for n in notes], beats)
    ends = time_to_beat([n[1] for n in notes], beats)
    m, ph = (choose_meter(onsets, notes) if meter == "auto" else (int(meter), 0))
    if meter != "auto":
        ph = choose_meter(onsets, notes, meters=(int(meter),))[1]
    shift = -ph
    first = onsets.min() + shift
    if first < 0:                                     # pickup: start one (or more) bars later
        shift += m * int(np.ceil(-first / m))
    bpm = float(60.0 / np.median(np.diff(beats)))
    n_bars = int(np.ceil((max(ends.max(), onsets.max()) + shift) / m)) + 1
    bar_bpm = bar_tempos(beats, shift, m, n_bars)
    ev = [(0, 0, mido.MetaMessage("time_signature", numerator=m, denominator=4))]
    if tempo_map:
        ev += [(j * m * TPQ, 0, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(b)))
               for j, b in enumerate(bar_bpm)]
    else:
        ev.append((0, 0, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm))))
    for (s, e, p, v, ch), bs, be in zip(notes, onsets, ends):
        ts = int(round((bs + shift) * TPQ))
        te = max(ts + 1, int(round((be + shift) * TPQ)))
        ev.append((te, 1, mido.Message("note_off", note=p, velocity=0, channel=ch)))
        ev.append((ts, 2, mido.Message("note_on", note=p, velocity=v, channel=ch)))
    ev.sort(key=lambda x: (x[0], x[1]))
    out = mido.MidiFile(ticks_per_beat=TPQ)
    tr = mido.MidiTrack(); out.tracks.append(tr)
    prev = 0
    for t, _, msg in ev:
        tr.append(msg.copy(time=t - prev)); prev = t
    info = {"retimed": True, "bpm": bpm, "meter": m, "n_beats": int(len(beats)), "bar_bpm": bar_bpm}
    return out, info

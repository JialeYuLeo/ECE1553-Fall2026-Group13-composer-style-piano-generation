"""Expressive MIDI clean-up applied before REMI tokenization: sustain pedal and beat re-timing.

These are the same two steps the GnM MAESTRO pipeline uses (ported unchanged from
gnm/sustain.py and gnm/retime.py on the `gnm` branch, our own code), so the transformer can be
trained on the same cleaned-up performances.

apply_sustain(mid)
  MAESTRO stores the sustain pedal as MIDI control change 64 (value >= 64 = down). A pianist
  often releases a key while the pedal is down, so the note keeps sounding until the pedal
  lifts. The shared REMI tokenizer doesn't encode the pedal, so those notes would end when
  the finger lifts. apply_sustain() moves each note_off to where the sound actually stops:
    * key released while the pedal is up      -> ends at the key release (unchanged)
    * key released while the pedal is down    -> ends when the pedal is released
    * same key struck again before that       -> ends at the new strike
    * still sounding at the end of the file   -> ends at the last event
  Pedal messages are dropped (their effect is now in the durations).

retime(mid, tempo_map=...)
  MAESTRO files are performances written on a nominal 120 BPM, 4/4 grid, so REMI's bars and
  positions are clock slots, not musical beats. retime() estimates the performer's beats
  and rewrites the MIDI so every beat lands on a quarter note:
    1. note onsets -> an onset-strength curve (velocity-weighted, 100 frames/s)
    2. dynamic-programming beat tracker (librosa.beat.beat_track, Ellis 2007) on that curve;
       between beats, time is interpolated linearly
    3. meter (3 or 4 beats per bar) and downbeat phase: the choice that maximises the accent
       (velocity, bass and long notes) on bar starts relative to other beats
    4. a MIDI where beat k sits at k quarter notes, with the chosen time signature and either
       one steady tempo (tempo_map=False: rubato flattened) or a set_tempo at every bar start
       (tempo_map=True: the local tempo of each bar is kept, so playback follows the
       performer's tempo curve bar by bar).
  The meter/downbeat estimate is a heuristic: bars are approximate, beats are the performer's.
"""
from __future__ import annotations

import mido
import numpy as np

# --------------------------------------------------------------------------- sustain

SUSTAIN_CC = 64
THRESHOLD = 64


def apply_sustain(mid: mido.MidiFile) -> tuple[mido.MidiFile, dict]:
    # 1. Merge all tracks into one time-ordered list of (absolute tick, message).
    events = []
    for track in mid.tracks:
        t = 0
        for m in track:
            t += m.time
            events.append((t, m))
    events.sort(key=lambda x: x[0])                      # stable: keeps file order per tick

    pedal_down = {}            # channel -> bool
    sounding = {}              # (channel, pitch) -> {"start", "velocity", "key_down"}
    notes = []                 # finished notes: (start, end, channel, pitch, velocity)
    meta = []                  # tempo / time signature messages to keep
    stats = {"notes": 0, "extended": 0, "restruck": 0}

    def finish(key, end):
        n = sounding.pop(key)
        notes.append((n["start"], max(end, n["start"]), key[0], key[1], n["velocity"]))

    last_t = 0
    for t, m in events:
        last_t = max(last_t, t)
        if m.type in ("set_tempo", "time_signature"):
            meta.append((t, m))
        elif m.type == "control_change" and m.control == SUSTAIN_CC:
            down = m.value >= THRESHOLD
            if pedal_down.get(m.channel) and not down:
                # Pedal lifts: every note whose key is already up stops now.
                for key in [k for k, n in sounding.items()
                            if k[0] == m.channel and not n["key_down"]]:
                    finish(key, t)
            pedal_down[m.channel] = down
        elif m.type == "note_on" and m.velocity > 0:
            key = (m.channel, m.note)
            if key in sounding:                          # re-strike while still sounding
                stats["restruck"] += 1
                finish(key, t)
            sounding[key] = {"start": t, "velocity": m.velocity, "key_down": True}
            stats["notes"] += 1
        elif m.type == "note_off" or (m.type == "note_on" and m.velocity == 0):
            key = (m.channel, m.note)
            if key not in sounding or not sounding[key]["key_down"]:
                continue
            if pedal_down.get(m.channel):
                sounding[key]["key_down"] = False        # keeps sounding until pedal lifts
                stats["extended"] += 1
            else:
                finish(key, t)
    for key in list(sounding):
        finish(key, last_t)

    # 2. Write one track: meta messages, then notes; note_offs before note_ons at the
    #    same tick so a re-struck pitch is closed before it reopens.
    out_events = [(t, 0, m) for t, m in meta]
    for start, end, ch, pitch, vel in notes:
        out_events.append((end, 1, mido.Message("note_off", channel=ch, note=pitch, velocity=0)))
        out_events.append((start, 2, mido.Message("note_on", channel=ch, note=pitch, velocity=vel)))
    out_events.sort(key=lambda x: (x[0], x[1]))
    out = mido.MidiFile(ticks_per_beat=mid.ticks_per_beat)
    track = mido.MidiTrack()
    out.tracks.append(track)
    prev = 0
    for t, _, m in out_events:
        track.append(m.copy(time=int(t - prev)))
        prev = t
    return out, stats


# --------------------------------------------------------------------------- re-timing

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

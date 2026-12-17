"""Put every MIDI file (real reference and generated, from any model) into the same form
before it is judged, so the evaluators compare the music, not how each model writes MIDI.

Views (chosen when the reference is built; scoring always uses the reference's view):
  performance  the file as it is (the original behaviour). Expressive models (velocity,
               human timing, pedal) look like the MAESTRO reference; one-velocity or
               grid-timed outputs (GnM, the VAE, most diffusion/piano-roll models) do not.
  notes        the sustain pedal is written into note lengths (a note sounds until the key
               and the pedal are both up, or the key is struck again), all pedal and other
               controller messages are dropped, and every note gets velocity 64. Dynamics and
               pedalling can no longer help or hurt any model; timing is kept.
  grid         `notes`, plus note starts and ends snapped to a 125 ms grid in absolute time
               (a 16th note at MAESTRO's nominal 120 BPM, the coarsest grid any of the team's
               models outputs). Fine timing can no longer help or hurt either.

Comparing a model across views shows how much of its score comes from expression
(performance - notes) and from fine timing (notes - grid). A ranking that holds in every
view does not depend on output format.
"""
from __future__ import annotations

import io
from pathlib import Path

import mido

VIEWS = ("performance", "notes", "grid")
VELOCITY = 64
GRID_S = 0.125
SUSTAIN_CC, THRESHOLD = 64, 64


def apply_sustain(mid: mido.MidiFile) -> mido.MidiFile:
    """Move each note_off to where the sound stops under the sustain pedal (CC64) and drop
    controller messages. Same rules as transformer/expressive.py."""
    events = []
    for track in mid.tracks:
        t = 0
        for m in track:
            t += m.time
            events.append((t, m))
    events.sort(key=lambda x: x[0])
    pedal_down, sounding, notes, meta = {}, {}, [], []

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
                for key in [k for k, n in sounding.items() if k[0] == m.channel and not n["key_down"]]:
                    finish(key, t)
            pedal_down[m.channel] = down
        elif m.type == "note_on" and m.velocity > 0:
            key = (m.channel, m.note)
            if key in sounding:
                finish(key, t)
            sounding[key] = {"start": t, "velocity": m.velocity, "key_down": True}
        elif m.type == "note_off" or (m.type == "note_on" and m.velocity == 0):
            key = (m.channel, m.note)
            if key not in sounding or not sounding[key]["key_down"]:
                continue
            if pedal_down.get(m.channel):
                sounding[key]["key_down"] = False
            else:
                finish(key, t)
    for key in list(sounding):
        finish(key, last_t)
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
    return out


def canonicalize(src, dst, view: str) -> Path:
    """Returns the path to judge: `src` itself for the performance view, otherwise `dst`
    written in the requested view."""
    if view not in VIEWS:
        raise ValueError(f"unknown view {view!r}; choose from {VIEWS}")
    if view == "performance":
        return Path(src)
    from symusic import Score
    buf = io.BytesIO()
    apply_sustain(mido.MidiFile(str(src))).save(file=buf)
    s = Score.from_midi(buf.getvalue()).to("second")
    for t in s.tracks:
        for n in t.notes:
            n.velocity = VELOCITY
            if view == "grid":
                start = round(n.time / GRID_S) * GRID_S
                end = max(start + GRID_S, round((n.time + n.duration) / GRID_S) * GRID_S)
                n.time, n.duration = start, end - start
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    s.to("tick").dump_midi(str(dst))
    return dst

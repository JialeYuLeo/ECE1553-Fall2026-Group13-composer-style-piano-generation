"""Apply the sustain pedal to note durations, before GnM's (pedal-unaware) converter.

MAESTRO records performances on pianos with pedal sensors. The sustain pedal is stored as
MIDI control change 64 (value >= 64 means pedal down). A pianist often releases a key
while the pedal is down, so the note keeps sounding until the pedal lifts. GnM's
converter only reads note_on / note_off, so those notes would end when the finger lifts.

apply_sustain() rewrites the MIDI so each note's note_off is placed where the sound
actually stops:
  * key released while the pedal is up      -> ends at the key release (unchanged)
  * key released while the pedal is down    -> ends when the pedal is released
  * same key struck again before that       -> ends at the new strike (a re-struck
                                               string restarts the note)
  * still sounding at the end of the file   -> ends at the last event
The result contains only tempo / time-signature meta messages and notes (pedal messages
are dropped: their effect is now in the durations), so the GnM vocabulary is unchanged.
"""
from __future__ import annotations

import mido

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

"""Write scores as 30-second MIDI files and optionally render them with FluidSynth."""

import subprocess

import mido

from hierarchical_diffusion.settings import HOLD, OFF

TICKS = 480  # per beat
VELOCITY = dict(melody=79, bass=58, added=51)


def line_notes(line):
    """Yield (start, stop, key) in ticks for one melody or bass line."""
    active, start = None, 0
    for i, symbol in enumerate([*line, OFF]):
        if symbol == HOLD:
            continue
        if active is not None:
            yield start, i * TICKS // 4, active
        active = int(symbol) + 21 if symbol < OFF else None
        start = i * TICKS // 4


def merge_notes(duet, voicings, low):
    """Combine the three parts into (start, stop, channel, key, velocity) rows.

    A piano key cannot be struck twice at once. The melody wins over the bass and the bass
    over added notes. An earlier note on the same key ends when the next one starts.
    """
    keys = {}
    for i, (first, second, length) in enumerate(voicings):
        for offset in (first, second):
            if offset:
                start, stop = i * TICKS // 2, (i + length) * TICKS // 2
                key = int(low[i] + offset + 21)
                keys.setdefault(key, {})[start] = (stop, 1, VELOCITY["added"])
    for channel, part in ((1, "bass"), (0, "melody")):
        for start, stop, key in line_notes(duet[channel]):
            keys.setdefault(key, {})[start] = (stop, channel, VELOCITY[part])
    end = duet.shape[1] * TICKS // 4
    for key, attacks in keys.items():
        limit = end
        for start in sorted(attacks, reverse=True):
            stop, channel, velocity = attacks[start]
            yield start, min(stop, limit), channel, key, velocity
            limit = start


def write_midi(path, bpm, rows):
    """Save two tracks with one fixed tempo. The file always lasts 30 seconds."""
    mid = mido.MidiFile(type=1, ticks_per_beat=TICKS)
    for channel, name in enumerate(("Melody", "Bass")):
        track = mid.add_track(name)
        if channel == 0:
            track.append(mido.MetaMessage("set_tempo", tempo=round(60_000_000 / bpm)))
            track.append(mido.MetaMessage("time_signature", numerator=4, denominator=4))
        track.append(mido.Message("program_change", channel=channel, program=0))
        events = []
        for start, stop, part, key, velocity in rows:
            if part == channel:
                events.extend([(start, velocity, key), (stop, 0, key)])
        last = 0
        for tick, velocity, key in sorted(events):
            kind = "note_on" if velocity else "note_off"
            track.append(
                mido.Message(kind, note=key, velocity=velocity, time=tick - last, channel=channel)
            )
            last = tick
        track.append(mido.MetaMessage("end_of_track", time=TICKS * bpm // 2 - last))
    path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(path)


def render_wav(path, soundfont):
    """Render next to the MIDI file. Requires the `fluidsynth` command."""
    wav = path.with_suffix(".wav")
    command = ["fluidsynth", "-ni", "-q", "-g", "0.6", "-r", "44100", "-F", str(wav)]
    subprocess.run([*command, str(soundfont), str(path)], check=True, stdout=subprocess.DEVNULL)
    return wav

"""MAESTRO piano notes on a performance-derived sixteenth-note grid."""

import unicodedata
from io import BytesIO

import numpy as np

from vae.settings import LABELS, STEPS

NAMES = (
    "Johann Sebastian Bach",
    "Ludwig van Beethoven",
    "Frédéric Chopin",
    "Franz Schubert",
    "OTHER",
)


def normalize(name):
    text = unicodedata.normalize("NFKD", name)
    return " ".join("".join(c for c in text if not unicodedata.combining(c)).casefold().split())


def label_for(composer):
    parts = [normalize(part) for part in composer.split("/")]
    if any(part in ("franz liszt", "liszt") for part in parts):
        return None
    if len(parts) == 1:
        for i, name in enumerate(NAMES):
            if parts[0] in (normalize(name), LABELS[i]):
                return i
    return LABELS.index("other")


def read_midi(path):
    import symusic

    tracks = [t for t in symusic.Score(str(path), ttype="second").tracks if not t.is_drum]
    arrays = [t.notes.numpy() for t in tracks if len(t.notes)]
    notes = np.concatenate(
        [np.column_stack((n["time"], n["pitch"], n["time"] + n["duration"])) for n in arrays]
    )
    controls = [c for track in tracks for c in track.controls if c.number == 64]
    controls.sort(key=lambda c: c.time)
    return notes[np.lexsort((notes[:, 1], notes[:, 0]))].astype(float), controls


def pedal_states(controls, ticks):
    """Use the last CC64 at or before each grid boundary, including held pedals."""
    times = [c.time for c in controls]
    down = np.array([False] + [c.value >= 64 for c in controls])
    return down[np.searchsorted(times, ticks, side="right")]


def beat_grid(notes):
    # MAESTRO performances have timing deviations. Infer beats from strikes,
    # not the nominal MIDI tempo. No assumption about bar or downbeat labels.
    import librosa
    from scipy.ndimage import gaussian_filter1d

    frames = np.rint(notes[:, 0] * 100).astype(int)
    strength = gaussian_filter1d(np.sqrt(np.bincount(frames)), 1.5)
    # A global autocorrelation estimate avoids an expensive per-frame tempogram.
    from scipy.signal import correlate

    ac = correlate(strength, strength, mode="full", method="fft")[len(strength) - 1 :]
    lags = np.arange(24, min(121, len(ac)))
    prior = np.exp(-0.5 * np.log2(lags / 50.0) ** 2)
    lag = lags[np.argmax(ac[lags] * prior)]
    _, beats = librosa.beat.beat_track(
        onset_envelope=strength, sr=100, hop_length=1, bpm=6000.0 / lag, units="frames", trim=False
    )
    if len(beats) < 9:
        raise ValueError("Fewer than eight complete beat intervals")
    return np.interp(np.arange(4 * (len(beats) - 1) + 1) / 4, np.arange(len(beats)), beats / 100)


def quantize(notes, grid):
    """Input contains only strikes in [grid[0],grid[-1]). Clip at next strike/end."""
    mid = (grid[1:] + grid[:-1]) * 0.5
    ts = np.searchsorted(mid, notes[:, 0]).clip(max=STEPS - 1)
    ends = np.maximum(ts + 1, np.searchsorted(mid, notes[:, 2]))
    keys = notes[:, 1].astype(int)
    # Same pitch and onset merge. Keep longest release, trim overlapping retriggers.
    table = np.zeros((STEPS, 128), dtype=np.int16)
    np.maximum.at(table, (ts, keys), ends)
    t, p = np.nonzero(table)
    order = np.lexsort((t, p))
    i, j = order[:-1], order[1:]
    end = table[t, p]
    end[i] = np.where(p[i] == p[j], np.minimum(end[i], t[j]), end[i])
    return np.column_stack((t, p, end - t)).astype(np.uint8)


def midi_bytes(score, pedal=None):
    import pretty_midi

    # Preserve the full 30 s timeline, including trailing silence.
    pm = pretty_midi.PrettyMIDI(initial_tempo=120, resolution=960)
    piano = pretty_midi.Instrument(program=0)
    for t, p, d in score:
        piano.notes.append(pretty_midi.Note(80, int(p), float(t) / 8, float(t + d) / 8))
    if pedal is not None:
        # Write only state changes. The final release also marks the end of the clip.
        previous = False
        for step, down in enumerate(pedal[:240]):
            if down != previous:
                piano.control_changes.append(
                    pretty_midi.ControlChange(64, 127 if down else 0, step / 8)
                )
                previous = down
    piano.control_changes.append(pretty_midi.ControlChange(64, 0, 30.0))
    pm.instruments.append(piano)
    buffer = BytesIO()
    pm.write(buffer)
    return buffer.getvalue()


def write_midi(path, score, pedal=None):
    path.write_bytes(midi_bytes(score, pedal))

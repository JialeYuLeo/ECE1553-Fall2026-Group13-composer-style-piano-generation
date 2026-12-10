"""MIDI -> GnM events, following the released midi2events_score conversion.

    python -m gnm.prepare --midi <root with one folder per category> --out <events root> \
        [--composer-from-folder]

For each MIDI: resample to 480 ticks/quarter; global tempo = time-weighted mean BPM,
snapped to 40/80/120/160; notes from note_on/note_off pairs; bars built from the time
signatures, keeping 2/4, 3/4, 4/4, 3/8, 6/8 and converting 5/4 -> 2/4+3/4,
6/4 -> 3/4+3/4, 12/8 -> 6/8+6/8, everything else -> 4/4; a short first bar is treated
as a pickup and right-aligned; onsets snap to 12 grid steps per quarter (6 per eighth in
x/8), durations to multiples of 40 ticks (80 in x/8), capped at the bar length; notes at
the same grid step are ordered high to low. Pieces with notes outside 21..108 are
skipped. Output: <out>/<category>/<name>.pkl = (events, bar_indices).

The composer token is Composer_<Folder> with --composer-from-folder (fine-tuning data),
otherwise Composer_None (pre-training data).
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

ALLOWED = [(2, 4), (3, 4), (4, 4), (3, 8), (6, 8)]


def ev(name, value):
    return {"name": name, "value": value}


def snap_tempo(bpm, allowed=(40, 80, 120, 160)):
    return min(allowed, key=lambda t: abs(t - bpm))


def _effective(num, den):
    if (num, den) in ALLOWED:
        return [(num, den)]
    return {(5, 4): [(2, 4), (3, 4)], (6, 4): [(3, 4), (3, 4)],
            (12, 8): [(6, 8), (6, 8)]}.get((num, den), [(4, 4)])


def _pickup_ts(num, den):
    if (num, den) in ALLOWED:
        return num, den
    return {(5, 4): (3, 4), (6, 4): (3, 4), (12, 8): (6, 8)}.get((num, den), (4, 4))


def _ticks_grids(num, den):
    if den == 8:
        return num * 240, num * 6
    return num * 480, num * 12


def midi_to_events(path, composer="None"):
    """`path` may also be an already-loaded mido.MidiFile (e.g. after apply_sustain)."""
    import mido
    mid = path if isinstance(path, mido.MidiFile) else mido.MidiFile(str(path))
    factor = 480 / mid.ticks_per_beat if mid.ticks_per_beat != 480 else 1.0
    msgs = []
    for track in mid.tracks:
        t = 0
        for m in track:
            t += m.time
            msgs.append((t * factor, m))
    msgs.sort(key=lambda x: x[0])

    cur, last, weighted, total = 500000, 0, 0.0, 0.0
    for t, m in msgs:
        if m.type == "set_tempo":
            weighted += 60000000 / cur * (t - last)
            total += t - last
            cur, last = m.tempo, t
    max_tick = msgs[-1][0] if msgs else 0
    if max_tick > last:
        weighted += 60000000 / cur * (max_tick - last)
        total += max_tick - last
    tempo = snap_tempo(weighted / total if total > 0 else 120)

    notes, on = [], {}
    for t, m in msgs:
        if m.type == "note_on" and m.velocity > 0:
            on[(m.channel, m.note)] = t
        elif m.type == "note_off" or (m.type == "note_on" and m.velocity == 0):
            k = (m.channel, m.note)
            if k in on:
                s = on.pop(k)
                notes.append({"start": s, "duration": t - s, "pitch": m.note})
    notes.sort(key=lambda n: n["start"])

    ts = [(t, m.numerator, m.denominator) for t, m in msgs if m.type == "time_signature"]
    if not ts:
        ts.append((0, 4, 4))
    if ts[0][0] != 0:
        ts.insert(0, (0, 4, 4))

    bars, cur_tick, ts_i = [], 0, 0
    while cur_tick < max_tick:
        if ts_i < len(ts) and cur_tick >= ts[ts_i][0]:
            cur_ts = ts[ts_i]
            ts_i += 1
        else:
            cur_ts = ts[ts_i - 1] if ts_i > 0 else (0, 4, 4)
        num, den = cur_ts[1], cur_ts[2]
        for en, ed in _effective(num, den):
            measure, grids = _ticks_grids(en, ed) if ed in (4, 8) else (en * 480, en * 12)
            orig_ticks, orig_grids = _ticks_grids(num, den) if den in (4, 8) else (num * 480, num * 12)
            pickup, offset = False, 0
            if cur_tick == 0 and orig_ticks < 1920:
                nn, nd = (ts[ts_i][1], ts[ts_i][2]) if ts_i < len(ts) else (4, 4)
                full_next = nn * 480 if nd == 4 else nn * 240 if nd == 8 else 1920
                if orig_ticks < full_next:
                    pickup = True
                    en, ed = _pickup_ts(nn, nd)
                    measure, grids = _ticks_grids(en, ed)
                    offset = grids - orig_grids
                    end = cur_tick + orig_ticks
                else:
                    end = cur_tick + measure
            else:
                end = cur_tick + measure
            bars.append({"start": cur_tick, "end": end, "num": en, "den": ed,
                         "measure": measure, "grids": grids, "pickup": pickup, "offset": offset})
            cur_tick = end
            if cur_tick >= max_tick:
                break
        if cur_tick >= max_tick:
            break

    seq = [ev("Composer", composer), ev("Tempo", tempo), ev("BOS", None)]
    bar_idx = []
    for bar in bars:
        by_grid = {}
        for n in notes:
            if not bar["start"] <= n["start"] < bar["end"]:
                continue
            local = n["start"] - bar["start"]
            if bar["pickup"]:
                length = bar["end"] - bar["start"]
                g = int(local / length * (bar["grids"] - bar["offset"])) + bar["offset"]
                allowed = length
            else:
                g = int(local / bar["measure"] * bar["grids"])
                allowed = bar["measure"]
            g = min(g, bar["grids"] - 1)
            unit = 40 if bar["den"] == 4 else 80
            d = max(round(n["duration"] / unit) * unit, unit)
            by_grid.setdefault(g, []).append({"pitch": n["pitch"], "duration": min(d, int(allowed))})
        bar_idx.append(len(seq))
        seq += [ev("Bar", None), ev("Time_Signature", f"{bar['num']}/{bar['den']}")]
        for g in sorted(by_grid):
            seq.append(ev("Beat", g))
            for n in sorted(by_grid[g], key=lambda n: n["pitch"], reverse=True):
                if not 21 <= n["pitch"] <= 108:
                    return None, None
                seq += [ev("Note_Pitch", n["pitch"]), ev("Note_Duration", int(n["duration"]))]
    seq.append(ev("EOS", None))
    return seq, bar_idx


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--midi", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--composer-from-folder", action="store_true")
    a = p.parse_args(argv)
    root, out = Path(a.midi), Path(a.out)
    ok = skipped = 0
    for f in sorted(root.rglob("*")):
        if f.suffix.lower() not in (".mid", ".midi"):
            continue
        cat = f.parent.name
        composer = cat.capitalize() if a.composer_from_folder else "None"
        try:
            events, bars = midi_to_events(f, composer)
        except Exception as e:                      # released script skips failures too
            print(f"skip {f}: {e}")
            events = None
        if events is None:
            skipped += 1
            continue
        (out / cat.lower()).mkdir(parents=True, exist_ok=True)
        with open(out / cat.lower() / f"{f.stem}.pkl", "wb") as fh:
            pickle.dump((events, bars), fh)
        ok += 1
    print(f"converted {ok}, skipped {skipped}")


if __name__ == "__main__":
    main()

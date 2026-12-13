"""Convert GnM event strings to MIDI, following the released events2score logic:
480 ticks per quarter; bar length from the time signature; 12 grid steps per quarter
(6 per eighth in 3/8 and 6/8); Note_Duration values are already in ticks; every note
gets velocity 64 (the representation has no dynamics).

Our addition (not in GnM): a BarTempo_<bpm> token after a bar's time signature sets the
tempo from that bar's start, so per-bar tempo tokens decode into a tempo curve. Sequences
without BarTempo tokens decode exactly as the released converter does."""
from __future__ import annotations

from symusic import Note, Score, Tempo, TimeSignature, Track

TPQ = 480


def bar_params(ts: str):
    num, den = (int(x) for x in ts.split("/"))
    bar_len = int(num * TPQ * (4 / den))
    if (num, den) in ((6, 8), (3, 8)):
        grids = num * 6
    else:
        grids = num * 12
    return num, den, bar_len, bar_len // grids


def events_to_score(tokens: list[str]) -> Score:
    score = Score(TPQ)
    track = Track(name="Piano", program=0)
    ts = "4/4"
    _, _, bar_len, tpg = bar_params(ts)
    tempos = {}                                  # tick -> qpm (last one at a tick wins)
    tick, grid, bar_start = 0, 0, None
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t.startswith("Tempo_") and bar_start is None:     # released: only before bar 1
            tempos[tick] = float(t.split("_")[1])
        elif t.startswith("BarTempo_") and bar_start is not None:
            tempos[bar_start] = float(t.split("_")[1])
        elif t == "Bar_None":
            if bar_start is not None:
                tick = bar_start + bar_len
            bar_start = tick        # released: the beat position is NOT reset at a bar
            if i + 1 < len(tokens) and tokens[i + 1].startswith("Time_Signature_"):
                ts = tokens[i + 1].split("_", 2)[2]
                num, den, bar_len, tpg = bar_params(ts)
                score.time_signatures.append(TimeSignature(tick, num, den))
                i += 1
        elif t.startswith("Beat_") and bar_start is not None:
            grid = int(t.split("_")[1])
        elif t.startswith("Note_Pitch_") and bar_start is not None:
            pitch = int(t.rsplit("_", 1)[1])
            dur = tpg
            if i + 1 < len(tokens) and tokens[i + 1].startswith("Note_Duration_"):
                dur = int(tokens[i + 1].rsplit("_", 1)[1])
                i += 1
            track.notes.append(Note(bar_start + grid * tpg, dur, pitch, 64))
        elif t == "EOS_None":
            break
        i += 1
    if not tempos:
        tempos[0] = 120.0
    for tk in sorted(tempos):
        score.tempos.append(Tempo(tk, tempos[tk]))
    if not score.time_signatures or score.time_signatures[0].time != 0:
        num, den, *_ = bar_params(ts)
        score.time_signatures.insert(0, TimeSignature(0, num, den))
    track.notes.sort(key=lambda n: (n.time, n.pitch))
    score.tracks.append(track)
    return score


def write_midi(tokens, path):
    events_to_score(tokens).dump_midi(str(path))

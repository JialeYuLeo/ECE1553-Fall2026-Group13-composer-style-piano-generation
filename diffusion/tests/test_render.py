"""Roll -> MIDI -> WAV path: upstream equivalence, round trip, clip boundaries."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from diffusion import render, upstream
from diffusion.checks import match_notes
from diffusion.preprocess import normalize, to_uint8
from diffusion.upstream import piano_roll_functions

from .conftest import make_midi


def roll_of(pm):
    return piano_roll_functions()["get_full_piano_roll"](pm, fs=100)


def through_pipeline(raw):
    """raw roll -> normalized -> upstream postprocess -> MIDI (what a decoded roll goes through)."""
    x = torch.from_numpy(normalize(to_uint8(raw)))[None]
    return render.roll_to_midi(render.postprocess(x)[0])


def test_postprocess_matches_upstream_decode_and_layout():
    g = torch.Generator().manual_seed(0)
    x = torch.rand(2, 3, 128, 256, generator=g) * 2 - 1
    ours = render.postprocess(x)
    up = upstream.midi_util_functions()["decode_sample_for_midi"](x.clone(), embed_model=None)
    assert ours.dtype == np.uint8 and ours.shape == (2, 3, 128, 256)
    assert np.array_equal(ours, up.numpy().transpose(0, 3, 1, 2))
    assert ours[x <= -0.95].max() == 0


def test_roll_to_midi_equals_upstream_save_piano_roll_midi(tmp_path):
    pm = make_midi([(60, 0.0, 0.5, 90), (62, 0.3, 1.2, 50), (62, 1.2, 1.6, 70), (72, 2.0, 2.56, 110)],
                   pedal=[(0.1, 100), (1.0, 0)])
    raw = roll_of(pm)[:, :, :256]
    u8 = render.postprocess(torch.from_numpy(normalize(to_uint8(raw)))[None])
    upstream.midi_util_functions()["save_piano_roll_midi"](u8.copy(), str(tmp_path), fs=100)
    theirs = upstream.pretty_midi.PrettyMIDI(str(tmp_path / "sample_0.midi"))
    mine_path = tmp_path / "mine.mid"
    render.write_midi(render.roll_to_midi(u8[0], release_pedal_at_end=False), mine_path)
    mine = upstream.pretty_midi.PrettyMIDI(str(mine_path))
    assert render.notes_of(mine) == render.notes_of(theirs)
    assert render.pedal_events(mine) == render.pedal_events(theirs)


def test_roundtrip_frame_exact_and_input_untouched():
    notes = [(60, 0.105, 0.5, 100), (64, 1.0, 1.5, 70), (64, 1.6, 2.0, 90), (21, 0.0, 0.3, 40), (108, 2.5, 3.0, 127)]
    raw = roll_of(make_midi(notes, pedal=[(0.2, 127), (2.2, 0)]))
    before = raw.copy()
    pm = through_pipeline(raw)
    assert np.array_equal(raw, before)
    m = match_notes(sorted(notes), render.notes_of(pm), tol_frames=0)
    assert m["f1"] == 1.0 and m["offset_exact_frac"] == 1.0 and m["velocity_exact_frac"] == 1.0
    assert render.pedal_events(pm) == [(0.2, 127), (2.2, 0)]


def test_restrike_keeps_first_velocity_upstream_limitation():
    raw = roll_of(make_midi([(64, 1.0, 1.5, 70), (64, 1.5, 2.0, 90)]))
    got = render.notes_of(through_pipeline(raw))
    assert [(p, s, e) for p, s, e, v in got] == [(64, 1.0, 1.5), (64, 1.5, 2.0)]
    assert [v for *_, v in got] == [70, 70]  # documented: re-strike velocity is not recoverable


def test_window_boundaries_and_pedal_release():
    pm = make_midi([(60, 0.5, 3.0, 80), (67, 9.5, 12.0, 60)], pedal=[(1.5, 127)])
    raw = roll_of(pm)
    s = 100  # window starts while note 60 is held; pedal goes down inside the window
    win = raw[:, :, s : s + 1024]
    out = through_pipeline(win)
    notes = render.notes_of(out)
    assert (60, 0.0, 2.0, 80) in notes  # crossing start: begins at 0 via first-column onset fix
    assert (67, 8.5, 10.24, 60) in notes  # crossing end: closed at clip end
    assert render.pedal_events(out) == [(0.5, 127), (10.24, 0)]  # spec: release pedal still down at clip end
    # no release appended when the pedal is already up
    out2 = through_pipeline(roll_of(make_midi([(60, 0.0, 1.0, 80)], pedal=[(0.1, 127), (0.5, 0)])))
    assert render.pedal_events(out2) == [(0.1, 127), (0.5, 0)]


def test_midi_to_wav(cfg, tmp_path):
    from diffusion.common import cfg_path

    sf = cfg_path(cfg, "soundfont")
    if not sf.exists():
        pytest.skip(f"{sf} missing")
    pytest.importorskip("shutil").which("fluidsynth") or pytest.skip("fluidsynth not installed")
    mid = render.write_midi(make_midi([(60, 0.0, 1.0, 100), (64, 0.5, 1.5, 90)]), tmp_path / "a.mid")
    info = render.midi_to_wav(mid, tmp_path / "a.wav", sf, 44100, 0.5, clip_seconds=2.0)
    assert info["non_silent"] and 2.0 < info["wav_seconds"] <= 6.0
    # the saved MIDI is not modified by rendering
    assert render.notes_of(upstream.pretty_midi.PrettyMIDI(str(mid))) == [(60, 0.0, 1.0, 100), (64, 0.5, 1.5, 90)]

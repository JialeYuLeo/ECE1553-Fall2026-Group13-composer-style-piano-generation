"""Representation, windowing and composer-mapping rules (spec §2)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from diffusion import preprocess as P
from diffusion.upstream import piano_roll_functions

from .conftest import make_midi


def roll_of(pm):
    return piano_roll_functions()["get_full_piano_roll"](pm, fs=100)


def test_roll_channels_and_orientation():
    pm = make_midi(
        notes=[(60, 0.105, 0.5, 100), (64, 1.0, 1.5, 70), (64, 1.5, 2.0, 90)],
        pedal=[(0.2, 127), (1.8, 0)],
    )
    r = roll_of(pm)
    assert r.shape[:2] == (3, 128)
    # channel 0: velocity on the MIDI-pitch row, no sustain extension past note end
    assert (r[0, 60, 10:50] == 100).all() and r[0, 60, 50:].max() == 0
    assert r[0, 60].sum() == 100 * 40 and np.count_nonzero(r[0, :60]) == 0
    # channel 1: onset frames only, including the repeated strike on 64
    assert np.flatnonzero(r[1, 64]).tolist() == [100, 150] and r[1, 60, 10] == 127
    assert set(np.unique(r[1])) <= {0.0, 127.0}
    # channel 2: quantized pedal events on piano rows 21..108 only, not a held mask
    assert (r[2, 21:109, 20] == 120).all() and (r[2, 21:109, 180] == 8).all()
    assert np.count_nonzero(r[2, :21]) == 0 and np.count_nonzero(r[2, 109:]) == 0
    assert np.count_nonzero(r[2, 21]) == 2
    # upstream: roll length is int(fs * end_time); an event exactly at end_time has no frame
    r2 = roll_of(make_midi([(60, 0.0, 1.0, 80)], pedal=[(0.5, 127), (2.0, 0)]))
    assert r2.shape[-1] == 200 and np.count_nonzero(r2[2, 21]) == 1


def test_overlapping_same_pitch_velocities_sum_like_upstream():
    r = roll_of(make_midi([(60, 0.0, 1.0, 100), (60, 0.5, 1.5, 80)]))
    assert r[0, 60, 60] == 180  # fork adds velocities; to_uint8 keeps it, normalize gives > 1
    assert P.normalize(P.to_uint8(r))[0, 60, 60] == pytest.approx(180 / 63.5 - 1)


def test_to_uint8_rejects_wrap():
    with pytest.raises(ValueError):
        P.to_uint8(np.full((3, 128, 4), 300.0))


def test_normalize_formula():
    x = P.normalize(np.array([0, 127, 64], dtype=np.uint8))
    assert x.dtype == np.float32
    assert x.tolist() == pytest.approx([-1.0, 1.0, 64 / 63.5 - 1])


@pytest.mark.parametrize(
    "n,window,stride,starts,incomplete",
    [(2560, 1024, 512, [0, 512, 1024, 1536], 1), (2048, 1024, 1024, [0, 1024], 0),
     (1000, 1024, 512, [], 2), (3071, 1024, 1024, [0, 1024], 1), (0, 1024, 512, [], 0)],
)
def test_window_starts(n, window, stride, starts, incomplete):
    assert P.window_starts(n, window, stride) == (starts, incomplete)


def test_background_rule():
    w = np.zeros((3, 128, 1024))
    assert P.is_background(w)
    w[2, 30, 5] = 8  # pedal-off event only: not background
    assert not P.is_background(w)


def _meta(rows):
    return pd.DataFrame(rows, columns=["canonical_composer", "canonical_title", "split", "midi_filename", "duration"])


def test_composer_mapping_rules():
    h = 3600.0
    meta = _meta([
        ("A", "a1", "train", "a1.mid", 10 * h), ("A", "a2", "validation", "a2.mid", 99 * h), ("A", "a3", "test", "a3.mid", h),
        ("B", "b1", "train", "b1.mid", 20 * h), ("B", "b2", "validation", "b2.mid", h),  # no test -> ineligible
        ("C", "c1", "train", "c1.mid", 5 * h), ("C", "c2", "validation", "c2.mid", h), ("C", "c3", "test", "c3.mid", h),
        ("D", "d1", "train", "d1.mid", 5 * h), ("D", "d2", "validation", "d2.mid", h), ("D", "d3", "test", "d3.mid", h),
        ("A / B", "x", "train", "x.mid", 50 * h), ("A / B", "y", "validation", "y.mid", h), ("A / B", "z", "test", "z.mid", h),
        ("E", "e1", "train", "e1.mid", 1 * h), ("E", "e2", "validation", "e2.mid", h), ("E", "e3", "test", "e3.mid", h),
    ])
    m = P.composer_mapping(meta, 3)
    # train hours only (A's 99 validation hours are ignored); B ineligible; C/D tie broken by name
    assert [c["name"] for c in m["classes"]] == ["A", "C", "D", "OTHER"]
    ids = P.assign_composer_ids(meta, m)
    assert ids[meta.canonical_composer == "A / B"].eq(3).all()
    assert ids[meta.canonical_composer == "B"].eq(3).all() and ids[meta.canonical_composer == "E"].eq(3).all()


def test_full_audit_mapping(cfg, maestro_ready):
    from diffusion.common import cfg_path, read_json

    m = read_json(cfg_path(cfg, "data_dir") / "composer_map.json")
    assert [c["name"] for c in m["classes"]] == ["Franz Schubert", "Ludwig van Beethoven", "Frédéric Chopin", "OTHER"]
    perfs, windows, _ = P.load_manifests(cfg)
    assert set(perfs.split) == {"train", "validation", "test"}
    # windows inherit their performance's split (no random splitting of overlapping windows)
    merged = windows.merge(perfs[["perf_id", "split"]], on="perf_id", suffixes=("", "_perf"))
    assert (merged.split == merged.split_perf).all()
    tr = windows[windows.split == "train"].start_frame
    ev = windows[windows.split != "train"].start_frame
    assert (tr % 512 == 0).all() and (ev % 1024 == 0).all()

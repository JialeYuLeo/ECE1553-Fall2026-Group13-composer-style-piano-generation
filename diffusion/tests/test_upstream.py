"""Vendored upstream integrity and extraction."""
from __future__ import annotations

import re

from diffusion import upstream
from diffusion.common import sha256_file

PATCHED = {"taming/models/klvae_pedal.py": "87a67c4dc792e22a17c667af35592b666e3f1873682be823f786cff9c591eedb"}


def _listed_hashes() -> dict[str, str]:
    text = (upstream.VENDOR_DIR / "UPSTREAM.md").read_text()
    return {m.group(2): m.group(1) for m in re.finditer(r"^([0-9a-f]{64})  (\S+)", text, re.M)}


def test_vendored_files_match_pinned_upstream():
    listed = _listed_hashes()
    assert len(listed) == 23
    for rel, digest in listed.items():
        actual = sha256_file(upstream.VENDOR_DIR / rel)
        assert actual == PATCHED.get(rel, digest), rel


def test_pretty_midi_is_vendored_fork():
    assert upstream.pretty_midi.__file__.startswith(str(upstream.VENDOR_DIR))
    # the fork's onset-aware API (stock PrettyMIDI has no `onset` argument)
    import inspect

    assert "onset" in inspect.signature(upstream.pretty_midi.PrettyMIDI.get_piano_roll).parameters


def test_constants_and_quantize_pedal():
    c = upstream.constants()
    assert (c["MIN_PIANO"], c["MAX_PIANO"], c["CC_SUSTAIN_PEDAL"]) == (21, 108, 64)
    q = upstream.piano_roll_functions()["quantize_pedal"]
    assert [q(v) for v in (0, 15, 16, 63, 64, 127)] == [8, 8, 24, 56, 72, 120]


def test_extracted_functions_report_upstream_file():
    f = upstream.piano_roll_to_pretty_midi()
    assert f.__code__.co_filename.endswith("music_rule_guidance/piano_roll_to_chord.py")
    assert f.__code__.co_firstlineno == 167  # def line at the pinned commit


def test_space_timesteps_ddim50():
    assert sorted(upstream.space_timesteps()(1000, "ddim50")) == list(range(0, 1000, 20))

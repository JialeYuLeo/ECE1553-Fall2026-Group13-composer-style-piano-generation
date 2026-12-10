"""Continuous roll -> MIDI -> WAV (spec §7 "Decode and render", steps 3-4).

1. ``postprocess``: upstream ``decode_sample_for_midi`` tail, unchanged (threshold -0.95,
   ``(x + 1) * 63.5``, clamp [0, 127], uint8). Upstream returns channels-last; we convert
   back to channels-first exactly as upstream ``scripts/sample_rule.py`` does.
2. ``roll_to_midi``: upstream ``save_piano_roll_midi`` first-column onset fix + upstream
   ``piano_roll_to_pretty_midi`` (channels-first). Spec addition: if the sustain pedal is
   still down at the clip end, a CC64=0 release is appended at the clip end. Notes are
   already closed at the clip end by the upstream converter.
3. ``midi_to_wav``: FluidSynth CLI with a SoundFont; settings are returned for the manifest.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import upstream

FS = 100


def postprocess(x: torch.Tensor) -> np.ndarray:
    """Continuous normalized roll [B,3,128,T] -> uint8 [B,3,128,T] (upstream thresholding)."""
    decode_sample_for_midi = upstream.midi_util_functions()["decode_sample_for_midi"]
    out = decode_sample_for_midi(x.detach().clone().float().cpu(), embed_model=None, scale_factor=1.0, threshold=-0.95)
    return out.numpy().transpose(0, 3, 1, 2).copy()  # channels-last -> channels-first


def roll_to_midi(roll_u8: np.ndarray, fs: int = FS, release_pedal_at_end: bool = True):
    """uint8 roll [3,128,T] (channels-first) -> pretty_midi.PrettyMIDI. Input is not modified."""
    if roll_u8.ndim != 3 or roll_u8.shape[:2] != (3, 128):
        raise ValueError(f"expected [3,128,T] roll, got {roll_u8.shape}")
    cur = roll_u8.copy()
    # --- upstream guided_diffusion/midi_util.py save_piano_roll_midi (onset branch) ---
    first_column = cur[0, :, 0]
    first_onset_pitch = first_column.nonzero()[0]
    cur[1, first_onset_pitch, 0] = 127
    cur = cur.astype(np.float32)
    pm = upstream.piano_roll_to_pretty_midi()(cur, fs=fs)
    # --- spec addition: release a pedal still held at the clip end ---
    end_time = roll_u8.shape[-1] / fs
    if release_pedal_at_end and pm.instruments:
        inst = pm.instruments[0]
        cc64 = sorted((c for c in inst.control_changes if c.number == 64), key=lambda c: c.time)
        if cc64 and cc64[-1].value > 0:
            inst.control_changes.append(upstream.pretty_midi.ControlChange(number=64, value=0, time=end_time))
    return pm


def write_midi(pm, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pm.write(str(path))
    return path


def fluidsynth_binary() -> str:
    exe = shutil.which("fluidsynth")
    if exe is None:
        raise FileNotFoundError("fluidsynth not found on PATH (brew install fluid-synth)")
    return exe


def midi_to_wav(
    midi_path: str | Path,
    wav_path: str | Path,
    soundfont: str | Path,
    sample_rate: int = 44100,
    gain: float = 0.5,
    clip_seconds: float | None = None,
) -> dict[str, Any]:
    """Render with FluidSynth (it adds its own natural release, ~2.9 s, after the last event).

    A silent CC64=0 at the clip end, added only to a temporary render copy, makes clips whose
    notes end early still render their full length. The saved MIDI is unchanged.
    """
    soundfont = Path(soundfont)
    if not soundfont.exists():
        raise FileNotFoundError(f"SoundFont not found: {soundfont}")
    wav_path = Path(wav_path)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    pm = upstream.pretty_midi.PrettyMIDI(str(midi_path))
    end = clip_seconds if clip_seconds is not None else pm.get_end_time()
    if not pm.instruments:
        pm.instruments.append(upstream.pretty_midi.Instrument(program=0))
    pm.instruments[0].control_changes.append(upstream.pretty_midi.ControlChange(number=64, value=0, time=end))
    with tempfile.TemporaryDirectory() as td:
        tmp_mid = Path(td) / "render.mid"
        pm.write(str(tmp_mid))
        cmd = [
            fluidsynth_binary(), "-ni", "-q", "-g", str(gain), "-r", str(sample_rate),
            "-T", "wav", "-F", str(wav_path), str(soundfont), str(tmp_mid),
        ]
        subprocess.run(cmd, check=True, capture_output=True, timeout=300)
    stats = wav_stats(wav_path)
    return {
        "renderer": "fluidsynth",
        "fluidsynth_version": fluidsynth_version(),
        "soundfont": soundfont.name,
        "sample_rate": sample_rate,
        "gain": gain,
        "release_tail": "FluidSynth natural release after the clip end (measured in wav_seconds)",
        "command": " ".join(Path(c).name if i in (0, len(cmd) - 2, len(cmd) - 1) else c for i, c in enumerate(cmd)),
        **stats,
    }


def fluidsynth_version() -> str:
    out = subprocess.run([fluidsynth_binary(), "--version"], capture_output=True, text=True).stdout
    return out.splitlines()[0].strip() if out else "unknown"


def wav_stats(path: str | Path) -> dict[str, Any]:
    with wave.open(str(path), "rb") as w:
        n, sr, ch, width = w.getnframes(), w.getframerate(), w.getnchannels(), w.getsampwidth()
        data = np.frombuffer(w.readframes(n), dtype={2: np.int16, 4: np.int32}[width]).astype(np.float64)
    full = float(np.iinfo({2: np.int16, 4: np.int32}[width]).max)
    rms = float(np.sqrt(np.mean((data / full) ** 2))) if data.size else 0.0
    peak = float(np.max(np.abs(data)) / full) if data.size else 0.0
    return {"wav_seconds": round(n / sr, 3), "channels": ch, "rms": round(rms, 5), "peak": round(peak, 5),
            "non_silent": bool(rms > 1e-4)}


def notes_of(pm) -> list[tuple[int, float, float, int]]:
    """(pitch, start, end, velocity) sorted, all instruments."""
    return sorted(
        (int(n.pitch), float(n.start), float(n.end), int(n.velocity)) for i in pm.instruments for n in i.notes
    )


def pedal_events(pm) -> list[tuple[float, int]]:
    return sorted((float(c.time), int(c.value)) for i in pm.instruments for c in i.control_changes if c.number == 64)

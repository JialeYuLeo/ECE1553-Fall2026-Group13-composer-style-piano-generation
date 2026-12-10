"""Shared fixtures. Tests that need downloaded assets or caches skip with an explicit reason."""
from __future__ import annotations

import warnings

import pytest
import torch

from diffusion.common import cfg_path, load_config

warnings.filterwarnings("ignore", message="pkg_resources is deprecated")


@pytest.fixture(scope="session")
def cfg():
    return load_config()


def _require(cfg, key: str):
    path = cfg_path(cfg, key)
    if not path.exists():
        pytest.skip(f"{path} missing (run `python -m diffusion.cli fetch` / the producing command)")
    return path


@pytest.fixture(scope="session")
def vae_cpu(cfg):
    """Frozen VAE on CPU (explicit compatibility device for tests)."""
    _require(cfg, "vae_ckpt")
    from diffusion.vae import load_vae

    vae, report = load_vae(cfg, torch.device("cpu"))
    return vae, report


@pytest.fixture(scope="session")
def maestro_ready(cfg):
    _require(cfg, "maestro_dir")
    if not (cfg_path(cfg, "data_dir") / "windows.csv.gz").exists():
        pytest.skip("window manifest missing (run `python -m diffusion.cli preprocess`)")
    return True


@pytest.fixture(scope="session")
def latent_cache(cfg):
    from diffusion.dataset import cache_dir_for, load_cache_manifest

    try:
        manifest = load_cache_manifest(cfg)
    except FileNotFoundError as e:
        pytest.skip(str(e))
    return cache_dir_for(cfg), manifest


def make_midi(notes, pedal=(), end_pad: float = 0.0):
    """PrettyMIDI (vendored fork) with one piano. notes: (pitch, start, end, velocity); pedal: (time, value)."""
    from diffusion.upstream import pretty_midi

    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0)
    for p, s, e, v in notes:
        inst.notes.append(pretty_midi.Note(velocity=v, pitch=p, start=s, end=e))
    for t, v in pedal:
        inst.control_changes.append(pretty_midi.ControlChange(number=64, value=v, time=t))
    pm.instruments.append(inst)
    return pm

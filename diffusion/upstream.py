"""Single entry point to the vendored rule-guided-music code (pinned commit below).

Everything this project reuses from Huang et al. is reached through this module:

* Light modules (DiTRotary, AutoencoderKL and its taming building blocks, the
  pretty_midi fork) are imported normally from ``vendor/rule_guided_music``.
* Pure functions that live in modules with heavy, unrelated module-level imports
  (matplotlib, torchvision, music21, MPI, the rule-guidance stack) are *extracted
  by name*: the vendored file is parsed with ``ast`` and only the named top-level
  function or constant is compiled and executed, in a namespace that holds exactly
  what it references. The code that runs is byte-identical to upstream and keeps
  upstream file names and line numbers in tracebacks.

See ``vendor/rule_guided_music/UPSTREAM.md`` for the file list, hashes and the one patch.
"""
from __future__ import annotations

import ast
import math
import os
import sys
import types
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

UPSTREAM_REPO = "https://github.com/yjhuangcd/rule-guided-music"
UPSTREAM_SHA = "8ab4fa72aad202af16c3ddf676615e52d3d85c63"
VENDOR_DIR = Path(__file__).resolve().parent / "vendor" / "rule_guided_music"
VAE_CONFIG_PATH = VENDOR_DIR / "taming-transformers" / "configs" / "pr" / "kl" / "f8-all-onset.yaml"

# Make upstream absolute imports (taming.*, pretty_midi, load_utils, guided_diffusion.*)
# resolve to the vendored copies. Only processes that import ``diffusion`` see this.
if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))

with warnings.catch_warnings():
    # The fork imports pkg_resources (setuptools<81 pinned for it); silence only that notice.
    warnings.filterwarnings("ignore", message="pkg_resources is deprecated", category=UserWarning)
    import pretty_midi  # noqa: E402  (the vendored, onset-aware fork)

if Path(pretty_midi.__file__).resolve().parent != (VENDOR_DIR / "pretty_midi").resolve():
    raise ImportError(
        f"pretty_midi resolved to {pretty_midi.__file__}, not the vendored fork in {VENDOR_DIR}. "
        "Uninstall stock pretty_midi from the diffusion environment."
    )


def _extract(relpath: str, names: list[str], namespace: dict[str, Any]) -> dict[str, Any]:
    """Compile and run only the named top-level defs/assignments of a vendored file."""
    path = VENDOR_DIR / relpath
    tree = ast.parse(path.read_text(), filename=str(path))
    wanted = set(names)
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            nodes.append(node)
            wanted.discard(node.name)
        elif isinstance(node, ast.Assign):
            targets = {
                elt.id
                for t in node.targets
                for elt in (t.elts if isinstance(t, ast.Tuple) else [t])
                if isinstance(elt, ast.Name)
            }
            if targets & wanted:
                nodes.append(node)
                wanted -= targets
    if wanted:
        raise LookupError(f"{sorted(wanted)} not found at top level of {relpath}")
    module = ast.Module(body=nodes, type_ignores=[])
    ns = dict(namespace)
    ns["__name__"] = f"rule_guided_music.{relpath[:-3].replace('/', '.')}"
    ns["__file__"] = str(path)
    exec(compile(module, str(path), "exec"), ns)  # noqa: S102 - pinned, vendored upstream source
    return {n: ns[n] for n in names}


class _DistUtilStub(types.SimpleNamespace):
    """Stands in for guided_diffusion.dist_util inside get_kl_input (single device)."""

    def __init__(self, device: torch.device):
        super().__init__(dev=lambda: device)


@lru_cache(maxsize=None)
def constants() -> dict[str, int]:
    out = _extract("music_rule_guidance/piano_roll_to_chord.py", ["MIN_PIANO", "MAX_PIANO"], {})
    out.update(_extract("datasets/piano_roll_all.py", ["CC_SUSTAIN_PEDAL"], {}))
    return out


@lru_cache(maxsize=None)
def piano_roll_functions() -> dict[str, Callable]:
    """``quantize_pedal`` and ``get_full_piano_roll`` from datasets/piano_roll_all.py."""
    c = constants()
    ns = {"np": np, "math": math, "pretty_midi": pretty_midi, **c}
    q = _extract("datasets/piano_roll_all.py", ["quantize_pedal"], ns)
    ns.update(q)
    return {**q, **_extract("datasets/piano_roll_all.py", ["get_full_piano_roll"], ns)}


@lru_cache(maxsize=None)
def piano_roll_to_pretty_midi() -> Callable:
    """music_rule_guidance/piano_roll_to_chord.py: piano_roll_to_pretty_midi (channels-first)."""
    ns = {"np": np, "math": math, "pretty_midi": pretty_midi, **constants()}
    return _extract("music_rule_guidance/piano_roll_to_chord.py", ["piano_roll_to_pretty_midi"], ns)[
        "piano_roll_to_pretty_midi"
    ]


class _NoPlot(types.SimpleNamespace):
    """``plt`` for save_piano_roll_midi: it always sets rcParams; plotting itself is unsupported."""

    def __init__(self) -> None:
        super().__init__(rcParams={})

    def __getattr__(self, name: str):
        raise RuntimeError(f"matplotlib.pyplot.{name} is not available (save_piano_roll=True unsupported)")


@lru_cache(maxsize=None)
def midi_util_functions() -> dict[str, Callable]:
    """guided_diffusion/midi_util.py: decode_sample_for_midi, save_piano_roll_midi."""
    ns = {
        "torch": torch,
        "np": np,
        "os": os,
        "math": math,
        "plt": _NoPlot(),
        "piano_roll_to_pretty_midi": piano_roll_to_pretty_midi(),
        **constants(),
    }
    return _extract("guided_diffusion/midi_util.py", ["decode_sample_for_midi", "save_piano_roll_midi"], ns)


@lru_cache(maxsize=None)
def space_timesteps() -> Callable:
    """guided_diffusion/respace.py: space_timesteps."""
    return _extract("guided_diffusion/respace.py", ["space_timesteps"], {})["space_timesteps"]


def get_kl_input(device: torch.device) -> Callable:
    """guided_diffusion/train_util.py: get_kl_input, bound to a single device (test oracle)."""
    from taming.modules.distributions.distributions import DiagonalGaussianDistribution

    ns = {"th": torch, "dist_util": _DistUtilStub(device), "DiagonalGaussianDistribution": DiagonalGaussianDistribution}
    return _extract("guided_diffusion/train_util.py", ["get_kl_input"], ns)["get_kl_input"]


def dit_module() -> types.ModuleType:
    """guided_diffusion/dit.py imported as-is (timm 0.9.2 + rotary-embedding-torch 0.3.2)."""
    with warnings.catch_warnings():
        # timm 0.9.2 uses torch.jit.script/interface at import; current torch flags them deprecated.
        warnings.filterwarnings("ignore", message=r"`torch\.jit\.", category=FutureWarning)
        from guided_diffusion import dit

    return dit


def autoencoder_kl_class() -> type:
    """taming/models/klvae_pedal.py: AutoencoderKL (patched base class, see UPSTREAM.md)."""
    from taming.models.klvae_pedal import AutoencoderKL

    return AutoencoderKL

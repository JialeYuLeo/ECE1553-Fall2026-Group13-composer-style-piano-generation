"""Shared helpers: config loading, paths, hashing, devices, seeding, JSON."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

DIFFUSION_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = DIFFUSION_DIR / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    with open(path or DEFAULT_CONFIG) as f:
        return yaml.safe_load(f)


def resolve(p: str | Path) -> Path:
    """Resolve a config path relative to diffusion/ (absolute paths pass through)."""
    p = Path(p)
    return p if p.is_absolute() else DIFFUSION_DIR / p


def cfg_path(cfg: dict, key: str) -> Path:
    return resolve(cfg["paths"][key])


def sha256_file(path: str | Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def get_device(name: str) -> torch.device:
    """Return the requested device. Never falls back silently to CPU.

    "auto" = CUDA if available (Colab), otherwise MPS (Apple Silicon).
    """
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps"
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        return torch.device("cuda")
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False")
        return torch.device("mps")
    if name == "cpu":
        return torch.device("cpu")
    raise ValueError(f"unsupported device {name!r} (use 'auto', 'cuda', 'mps' or 'cpu')")


def default_device() -> torch.device:
    return get_device("auto")


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=_json_default) + "\n")
    tmp.replace(path)


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)}")

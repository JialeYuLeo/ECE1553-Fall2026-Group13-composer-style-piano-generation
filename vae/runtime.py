"""Device selection and atomic run artifacts."""

import json
import os
from datetime import datetime

import numpy as np
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def amp(cfg):
    return torch.autocast(
        DEVICE.type,
        dtype=torch.bfloat16,
        enabled=cfg["bf16"] and DEVICE.type == "cuda" and torch.cuda.is_bf16_supported(),
    )


def fresh(parent):
    path = parent / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path.mkdir(parents=True, exist_ok=False)
    return path


def save(path, obj):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    if path.suffix == ".pt":
        # Keep the process-specific temporary name out of the checkpoint bytes.
        with tmp.open("wb") as f:
            torch.save(obj, f)
    else:
        tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), "utf8")
    os.replace(tmp, path)


def atomic_npz(path, **values):
    temp = path.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(temp, **values)
    os.replace(temp, path)

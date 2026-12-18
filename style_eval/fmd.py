"""Helpers for the official CLaMP 2 / OAS Frechet Music Distance report."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .canonical import VIEWS, canonicalize
from .clips import clip_midi
from .labels import LABELS, to_label


def build_reference(data_root, out_dir, clip_seconds=30.0, max_clips=8,
                    view="performance"):
    """Write persistent MAESTRO train/test MIDI clip folders for FMD."""
    if view not in VIEWS:
        raise ValueError(f"unknown view {view!r}; choose from {VIEWS}")
    root, out_dir = Path(data_root), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        old = out_dir / split
        if old.exists():
            shutil.rmtree(old)
    with tempfile.TemporaryDirectory() as tmp:
        for split in ("train", "test"):
            frame = pd.read_csv(root / "data" / "processed" / f"{split}.csv",
                                encoding="utf-8-sig")
            for row in frame.itertuples():
                label = to_label(row.composer)
                if label not in LABELS:
                    continue
                source = root / row.midi_path
                canon = canonicalize(source, Path(tmp) / "canonical" / f"{row.sample_id}.mid", view)
                clips = clip_midi(canon, Path(tmp) / split, clip_seconds, max_clips,
                                  prefix=row.sample_id)
                target = out_dir / split / label
                target.mkdir(parents=True, exist_ok=True)
                for clip in clips:
                    shutil.copy2(clip, target / clip.name)
    (out_dir / "metadata.txt").write_text(
        f"clip_seconds={clip_seconds}\nmax_clips={max_clips}\nview={view}\n")


def score_group(metric, reference_dir, generated_paths, test_paths, rng):
    """Score generated clips and an equal-count held-out-real baseline."""
    generated_paths = list(generated_paths)
    test_paths = list(test_paths)
    n = min(len(generated_paths), len(test_paths))
    if n < 2:
        return {"fmd_clamp2_oas": np.nan, "real_fmd_clamp2_oas": np.nan,
                "fmd_n": n}
    # Use the same number of generated and real test clips; the real training
    # reference remains fixed across every model and baseline comparison.
    with tempfile.TemporaryDirectory() as tmp:
        gen_dir, real_dir = Path(tmp) / "generated", Path(tmp) / "real_test"
        gen_dir.mkdir(); real_dir.mkdir()
        gen_picks = rng.choice(len(generated_paths), n, replace=False)
        for i, j in enumerate(gen_picks):
            shutil.copy2(generated_paths[int(j)], gen_dir / f"generated_{i:05d}.mid")
        picks = rng.choice(len(test_paths), n, replace=False)
        for i, j in enumerate(picks):
            shutil.copy2(test_paths[int(j)], real_dir / f"real_{i:05d}.mid")
        return {
            "fmd_clamp2_oas": float(metric.score(reference_path=reference_dir,
                                                 test_path=gen_dir)),
            "real_fmd_clamp2_oas": float(metric.score(reference_path=reference_dir,
                                                      test_path=real_dir)),
            "fmd_n": n,
        }


def score_composer_sanity(metric, reference_root, out_path, max_n=20, seed=0):
    """Check whether CLaMP 2 separates Bach and Chopin beyond its real-data baseline."""
    root = Path(reference_root)
    bach_train = root / "train" / "bach"
    bach_test = sorted((root / "test" / "bach").glob("*.mid"))
    chopin_test = sorted((root / "test" / "chopin").glob("*.mid"))
    n = min(max_n, len(bach_test), len(chopin_test))
    if n < 2:
        return
    rng = np.random.default_rng(seed)
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        same_dir, cross_dir = base / "same_composer", base / "cross_composer"
        same_dir.mkdir(); cross_dir.mkdir()
        for i, j in enumerate(rng.choice(len(bach_test), n, replace=False)):
            shutil.copy2(bach_test[int(j)], same_dir / f"clip_{i:05d}.mid")
        for i, j in enumerate(rng.choice(len(chopin_test), n, replace=False)):
            shutil.copy2(chopin_test[int(j)], cross_dir / f"clip_{i:05d}.mid")
        same = metric.score(reference_path=bach_train, test_path=same_dir)
        cross = metric.score(reference_path=bach_train, test_path=cross_dir)
    pd.DataFrame([{"comparison": "real_bach_test_vs_train", "fmd_clamp2_oas": float(same), "n_test_clips": n},
                  {"comparison": "real_chopin_test_vs_bach_train", "fmd_clamp2_oas": float(cross), "n_test_clips": n}]
                 ).to_csv(out_path, index=False)

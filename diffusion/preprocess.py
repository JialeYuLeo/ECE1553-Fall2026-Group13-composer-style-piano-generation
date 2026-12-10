"""MAESTRO manifest, composer audit and piano-roll generation (spec §2).

Representation is Huang's, unchanged: ``get_full_piano_roll`` from the pinned
``datasets/piano_roll_all.py`` (via ``upstream.piano_roll_functions``) on the
vendored onset-aware pretty_midi fork, fs = 100. Raw rolls are (3, 128, T):
channel 0 key activity/velocity (no sustain extension), channel 1 onsets (127),
channel 2 quantized CC64 pedal-change events (bin centres 8..120, rows 21..108).

Upstream stores rolls with ``.astype(np.uint8)`` and loads them as
``x = roll / 63.5 - 1`` without clipping; ``to_uint8``/``normalize`` reproduce
that exactly. Channel-0 values above 127 (velocities summed by the fork where
same-pitch notes overlap) are counted by the audit rather than silently changed.
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from . import upstream
from .common import cfg_path, read_json, resolve, sha256_file, write_json

METADATA_NAME = "maestro-v3.0.0.csv"
SPLITS = ("train", "validation", "test")
OTHER_NAME = "OTHER"


# --------------------------------------------------------------------------- data files
def extract_maestro(zip_path: Path, maestro_dir: Path) -> Path:
    """Extract the MIDI-only archive once (rejects absolute/parent paths)."""
    if (maestro_dir / METADATA_NAME).exists():
        return maestro_dir
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if name.startswith("/") or ".." in Path(name).parts:
                raise ValueError(f"unsafe path in archive: {name}")
        z.extractall(maestro_dir.parent)
    if not (maestro_dir / METADATA_NAME).exists():
        raise FileNotFoundError(f"{METADATA_NAME} not found under {maestro_dir} after extraction")
    return maestro_dir


def load_metadata(maestro_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(maestro_dir / METADATA_NAME)
    missing = {"canonical_composer", "canonical_title", "split", "midi_filename", "duration"} - set(df.columns)
    if missing:
        raise ValueError(f"metadata missing columns {missing}")
    bad = set(df.split) - set(SPLITS)
    if bad:
        raise ValueError(f"unexpected split values {bad}")
    return df.reset_index(drop=True)


def metadata_fingerprint(maestro_dir: Path) -> str:
    return sha256_file(maestro_dir / METADATA_NAME)


# --------------------------------------------------------------------------- composers
def is_multi_composer(name: str) -> bool:
    return "/" in name


def composer_mapping(meta: pd.DataFrame, num_targets: int) -> dict[str, Any]:
    """Three eligible single composers by training hours (desc, name tie-break) + OTHER.

    Eligible = single composer with >=1 performance in validation and in test.
    Validation/test are used only for that eligibility check, never for ranking.
    """
    single = meta[~meta.canonical_composer.map(is_multi_composer)]
    hours = single[single.split == "train"].groupby("canonical_composer").duration.sum() / 3600.0
    present = single.groupby("canonical_composer").split.agg(set)
    ranking = []
    for name, h in sorted(hours.items(), key=lambda kv: (-kv[1], kv[0])):
        splits = present.get(name, set())
        ranking.append(
            {
                "name": name,
                "train_hours": round(float(h), 4),
                "eligible": {"validation", "test"} <= splits,
            }
        )
    targets = [r["name"] for r in ranking if r["eligible"]][:num_targets]
    if len(targets) < num_targets:
        raise RuntimeError(f"only {len(targets)} eligible composers found")
    classes = [{"id": i, "name": n} for i, n in enumerate(targets)]
    classes.append({"id": num_targets, "name": OTHER_NAME})
    return {
        "classes": classes,
        "name_to_id": {n: i for i, n in enumerate(targets)},
        "other_id": num_targets,
        "ranking_by_train_hours": ranking,
    }


def assign_composer_ids(meta: pd.DataFrame, mapping: dict[str, Any]) -> pd.Series:
    ids = meta.canonical_composer.map(mapping["name_to_id"]).fillna(mapping["other_id"]).astype(int)
    # multi-composer entries can never be a target, even if one listed name is a target
    assert not (meta.canonical_composer.map(is_multi_composer) & (ids != mapping["other_id"])).any()
    return ids


# --------------------------------------------------------------------------- rolls
def midi_to_roll(midi_path: str | Path, fs: int = 100) -> np.ndarray:
    """Upstream get_full_piano_roll on the vendored fork. Returns float64 (3, 128, T)."""
    midi = upstream.pretty_midi.PrettyMIDI(str(midi_path))
    return upstream.piano_roll_functions()["get_full_piano_roll"](midi, fs=fs)


def to_uint8(roll: np.ndarray) -> np.ndarray:
    """Upstream storage cast (datasets/piano_roll_all.py: ``.astype(np.uint8)``).

    Values above 255 would wrap in numpy's cast; they never occur in MAESTRO (the
    audit verifies it) and are rejected here rather than wrapped silently.
    """
    if roll.max(initial=0) > 255 or roll.min(initial=0) < 0:
        raise ValueError(f"roll values outside [0, 255]: min {roll.min()}, max {roll.max()}")
    return roll.astype(np.uint8)


def normalize(roll_u8: np.ndarray) -> np.ndarray:
    """x = roll / 63.5 - 1 as float32 (upstream loaders; channels not normalized separately)."""
    return roll_u8.astype(np.float32) / 63.5 - 1.0


def window_starts(num_frames: int, window: int, stride: int) -> tuple[list[int], int]:
    """Complete-window starts and the number of incomplete final windows discarded."""
    complete = list(range(0, num_frames - window + 1, stride)) if num_frames >= window else []
    candidates = len(range(0, num_frames, stride)) if num_frames > 0 else 0
    return complete, candidates - len(complete)


def is_background(window_raw: np.ndarray) -> bool:
    """Upstream background is 0 in every channel before normalization."""
    return float(window_raw.max()) == 0.0


# --------------------------------------------------------------------------- audit
@dataclass
class PerfJob:
    index: int
    midi_path: str
    split: str
    fs: int
    window: int
    stride: int


def _scan_performance(job: PerfJob) -> dict[str, Any]:
    midi = upstream.pretty_midi.PrettyMIDI(job.midi_path)
    roll = upstream.piano_roll_functions()["get_full_piano_roll"](midi, fs=job.fs)
    num_frames = roll.shape[-1]
    starts, incomplete = window_starts(num_frames, job.window, job.stride)
    windows = []
    for s in starts:
        w = roll[:, :, s : s + job.window]
        windows.append(
            {
                "start_frame": s,
                "background": is_background(w),
                "ch0_over127": int((w[0] > 127).sum()),
                "max_value": float(w.max()),
            }
        )
    ch0 = roll[0]
    return {
        "index": job.index,
        "num_frames": num_frames,
        "num_instruments": len(midi.instruments),
        "num_notes": sum(len(i.notes) for i in midi.instruments),
        "num_cc64": sum(1 for i in midi.instruments for c in i.control_changes if c.number == 64),
        "incomplete_windows": incomplete,
        "roll_max": float(roll.max()),
        "ch0_frames_over127": int((ch0 > 127).sum()),
        "ch0_frames_over255": int((ch0 > 255).sum()),
        "ch0_max": float(ch0.max()),
        "ch1_values": sorted({float(v) for v in np.unique(roll[1])}),
        "ch2_nonpiano_rows_nonzero": int(np.count_nonzero(roll[2, :21]) + np.count_nonzero(roll[2, 109:])),
        "windows": windows,
    }


def run_audit(cfg: dict[str, Any], limit: int | None = None) -> dict[str, Any]:
    """Scan every MAESTRO performance; write manifests + composer map + audit report."""
    dcfg = cfg["data"]
    maestro_dir = extract_maestro(cfg_path(cfg, "maestro_zip"), cfg_path(cfg, "maestro_dir"))
    meta = load_metadata(maestro_dir)
    mapping = composer_mapping(meta, dcfg["num_target_composers"])
    meta["composer_id"] = assign_composer_ids(meta, mapping)
    if limit:
        meta = meta.groupby("split", group_keys=False).head(limit).reset_index(drop=True)

    jobs = [
        PerfJob(
            index=i,
            midi_path=str(maestro_dir / row.midi_filename),
            split=row.split,
            fs=dcfg["fs"],
            window=dcfg["window_frames"],
            stride=dcfg["train_stride"] if row.split == "train" else dcfg["eval_stride"],
        )
        for i, row in meta.iterrows()
    ]
    results: list[dict] = [None] * len(jobs)  # type: ignore[list-item]
    with ProcessPoolExecutor(max_workers=dcfg["num_workers"]) as ex:
        for res in tqdm(ex.map(_scan_performance, jobs, chunksize=4), total=len(jobs), desc="audit"):
            results[res["index"]] = res

    perf_rows, window_rows = [], []
    for row, res in zip(meta.itertuples(), results):
        perf_rows.append(
            {
                "perf_id": row.Index,
                "midi_filename": row.midi_filename,
                "split": row.split,
                "canonical_composer": row.canonical_composer,
                "canonical_title": row.canonical_title,
                "composer_id": row.composer_id,
                "duration_s": row.duration,
                **{k: v for k, v in res.items() if k not in ("index", "windows", "ch1_values")},
            }
        )
        for w in res["windows"]:
            window_rows.append(
                {
                    "perf_id": row.Index,
                    "midi_filename": row.midi_filename,
                    "split": row.split,
                    "composer_id": row.composer_id,
                    **w,
                }
            )
    perfs = pd.DataFrame(perf_rows)
    windows = pd.DataFrame(window_rows)
    ch1_values = sorted({v for r in results for v in r["ch1_values"]})

    report = summarize(meta, perfs, windows, mapping, ch1_values)
    report["maestro_metadata_sha256"] = metadata_fingerprint(maestro_dir)
    report["upstream_vae_overlap"] = upstream_overlap(cfg, meta)
    report["limited_to_per_split"] = limit

    data_dir = cfg_path(cfg, "data_dir") if not limit else cfg_path(cfg, "outputs_dir") / "audit_limited"
    data_dir.mkdir(parents=True, exist_ok=True)
    perfs.to_csv(data_dir / "performances.csv", index=False)
    windows.to_csv(data_dir / "windows.csv.gz", index=False)
    write_json(data_dir / "composer_map.json", mapping)
    write_json(data_dir / "audit.json", report)
    (data_dir / "audit.md").write_text(render_audit_md(report))
    return report


def summarize(meta, perfs, windows, mapping, ch1_values) -> dict[str, Any]:
    names = {c["id"]: c["name"] for c in mapping["classes"]}
    per_class = []
    for split in SPLITS:
        for cid, name in names.items():
            p = perfs[(perfs.split == split) & (perfs.composer_id == cid)]
            w = windows[(windows.split == split) & (windows.composer_id == cid)]
            per_class.append(
                {
                    "split": split,
                    "class_id": cid,
                    "class_name": name,
                    "performances": len(p),
                    "compositions": int(p.groupby(["canonical_composer", "canonical_title"]).ngroups),
                    "hours": round(float(p.duration_s.sum() / 3600), 3),
                    "complete_windows": len(w),
                    "background_dropped": int(w.background.sum()),
                    "usable_windows": int((~w.background).sum()),
                }
            )
    per_split = []
    for split in SPLITS:
        p = perfs[perfs.split == split]
        w = windows[windows.split == split]
        per_split.append(
            {
                "split": split,
                "performances": len(p),
                "hours": round(float(p.duration_s.sum() / 3600), 3),
                "complete_windows": len(w),
                "incomplete_windows_discarded": int(p.incomplete_windows.sum()),
                "background_only_dropped": int(w.background.sum()),
                "usable_windows": int((~w.background).sum()),
                "usable_windows_with_ch0_over127": int(((~w.background) & (w.ch0_over127 > 0)).sum()),
            }
        )
    per_composer = (
        perfs.assign(hours=perfs.duration_s / 3600)
        .groupby(["canonical_composer", "split"])
        .agg(performances=("perf_id", "size"), compositions=("canonical_title", "nunique"), hours=("hours", "sum"))
        .reset_index()
    )
    usable = windows[~windows.background].merge(
        perfs[["perf_id", "canonical_composer"]], on="perf_id"
    ).groupby(["canonical_composer", "split"]).size().rename("usable_windows")
    per_composer = per_composer.merge(usable.reset_index(), how="left", on=["canonical_composer", "split"]).fillna(
        {"usable_windows": 0}
    )
    multi = meta[meta.canonical_composer.map(is_multi_composer)]
    dup = meta.groupby(["canonical_composer", "canonical_title"]).split.agg(lambda s: sorted(set(s)))
    cross_split = [
        {"composer": c, "title": t, "splits": s} for (c, t), s in dup.items() if len(s) > 1
    ]
    return {
        "composer_classes": mapping["classes"],
        "ranking_by_train_hours": mapping["ranking_by_train_hours"][:12],
        "per_split": per_split,
        "per_class": per_class,
        "per_composer": json.loads(per_composer.round(3).to_json(orient="records")),
        "multi_composer_entries": {
            "count": len(multi),
            "assigned_to": OTHER_NAME,
            "names": sorted(set(multi.canonical_composer)),
        },
        "duplicate_composer_title_across_splits": {"count": len(cross_split), "items": cross_split},
        "representation_checks": {
            "max_instruments_per_file": int(perfs.num_instruments.max()),
            "files_with_ch0_over127": int((perfs.ch0_frames_over127 > 0).sum()),
            "ch0_frames_over127_total": int(perfs.ch0_frames_over127.sum()),
            "ch0_frames_over255_total": int(perfs.ch0_frames_over255.sum()),
            "ch0_max": float(perfs.ch0_max.max()),
            "ch1_distinct_values": ch1_values,
            "ch2_nonzero_outside_piano_rows": int(perfs.ch2_nonpiano_rows_nonzero.sum()),
            "roll_frames_total": int(perfs.num_frames.sum()),
        },
        "sampling": "natural: training windows are shuffled uniformly, no class reweighting/oversampling",
    }


def upstream_overlap(cfg: dict[str, Any], meta: pd.DataFrame) -> dict[str, Any]:
    """Which of our held-out MAESTRO files are in Huang's training file list (VAE exposure)."""
    path = cfg_path(cfg, "upstream_midi_list")
    if not path.exists():
        return {"status": "unknown", "reason": f"{path} missing"}
    up = pd.read_csv(path)
    up_m = up[up.dataset == "maestro"]
    joined = meta.merge(up_m[["midi_filename", "split"]].rename(columns={"split": "upstream_split"}),
                        on="midi_filename", how="left")
    out = {
        "upstream_list_sha256": sha256_file(path),
        "upstream_datasets": up.dataset.value_counts().to_dict(),
        "note": (
            "all_midi.csv is the file list in Huang's repo; the released VAE README does not state "
            "its exact training subset, so exposure below is upper-bound evidence, not proof."
        ),
    }
    for split in SPLITS:
        j = joined[joined.split == split]
        out[split] = {
            "performances": len(j),
            "in_upstream_list": int(j.upstream_split.notna().sum()),
            "upstream_split_counts": j.upstream_split.fillna("absent").value_counts().to_dict(),
        }
    return out


def render_audit_md(r: dict[str, Any]) -> str:
    lines = ["# MAESTRO v3 data audit (MusicDiT-Small)", ""]
    lines += ["## Conditioning classes (ranked by training hours only)", ""]
    for c in r["composer_classes"]:
        lines.append(f"- {c['id']}: {c['name']}")
    lines += ["", "| rank | composer | train h | val+test present |", "|---|---|---|---|"]
    for i, x in enumerate(r["ranking_by_train_hours"]):
        lines.append(f"| {i + 1} | {x['name']} | {x['train_hours']:.2f} | {x['eligible']} |")
    lines += ["", "## Per split", "", "| split | perfs | hours | complete windows | incomplete discarded | background-only dropped | usable | usable w/ ch0>127 |", "|---|---|---|---|---|---|---|---|"]
    for s in r["per_split"]:
        lines.append(
            f"| {s['split']} | {s['performances']} | {s['hours']} | {s['complete_windows']} | "
            f"{s['incomplete_windows_discarded']} | {s['background_only_dropped']} | {s['usable_windows']} | "
            f"{s['usable_windows_with_ch0_over127']} |"
        )
    lines += ["", "## Per class and split", "", "| split | class | perfs | compositions | hours | usable windows | background dropped |", "|---|---|---|---|---|---|---|"]
    for c in r["per_class"]:
        lines.append(
            f"| {c['split']} | {c['class_id']} {c['class_name']} | {c['performances']} | {c['compositions']} | "
            f"{c['hours']} | {c['usable_windows']} | {c['background_dropped']} |"
        )
    m = r["multi_composer_entries"]
    lines += ["", f"## Multi-composer entries: {m['count']} performances -> {m['assigned_to']}", ""]
    lines += [f"- {n}" for n in m["names"]]
    d = r["duplicate_composer_title_across_splits"]
    lines += ["", f"## Composer/title pairs present in more than one split: {d['count']}", ""]
    lines += [f"- {x['composer']} — {x['title']}: {', '.join(x['splits'])}" for x in d["items"]]
    lines += ["", "## Representation checks", "", "```", json.dumps(r["representation_checks"], indent=2), "```"]
    lines += ["", "## Upstream VAE training-list overlap", "", "```", json.dumps(r["upstream_vae_overlap"], indent=2), "```", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- manifests
def load_manifests(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    d = cfg_path(cfg, "data_dir")
    if not (d / "windows.csv.gz").exists():
        raise FileNotFoundError(f"{d}/windows.csv.gz missing; run `python -m diffusion.cli preprocess` first")
    return pd.read_csv(d / "performances.csv"), pd.read_csv(d / "windows.csv.gz"), read_json(d / "composer_map.json")


def manifest_fingerprint(cfg: dict[str, Any]) -> str:
    d = cfg_path(cfg, "data_dir")
    h = hashlib.sha256()
    for name in ("performances.csv", "windows.csv.gz", "composer_map.json"):
        h.update(sha256_file(d / name).encode())
    return h.hexdigest()


def maestro_path(cfg: dict[str, Any], midi_filename: str) -> Path:
    return cfg_path(cfg, "maestro_dir") / midi_filename


__all__ = [
    "extract_maestro", "load_metadata", "composer_mapping", "assign_composer_ids", "midi_to_roll",
    "to_uint8", "normalize", "window_starts", "is_background", "run_audit", "load_manifests",
    "manifest_fingerprint", "maestro_path", "resolve",
]

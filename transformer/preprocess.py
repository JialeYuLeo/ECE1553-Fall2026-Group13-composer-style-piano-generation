"""Build a variant of the shared REMI data with the expressive clean-up applied (sustain pedal,
beat-tracked re-timing, per-bar tempo), for training the transformer on it.

    # all steps: sustain + beat re-timing + per-bar tempo (what the GnM pipeline uses)
    python -m transformer.preprocess --data-root . --out data/processed_expressive
    # sustain only (timing untouched)
    python -m transformer.preprocess --data-root . --out data/processed_sustain --retime none

Reads the shared manifests (data/processed/{train,validation,test}.csv) and the raw MAESTRO
MIDI they point to (data/raw/...), applies the steps (transformer/expressive.py), and
tokenizes with the shared tokenizer (data/processed/remi/tokenizer.json), so the vocabulary
and the model's input format are unchanged. Writes, in the same layout as data/processed:
    <out>/{split}.csv           same rows and columns; remi_path/remi_token_count/remi_valid
                                point to the new tokens, plus prep_* columns
    <out>/remi/<sample_id>.json token ids
    <out>/remi/tokenizer.json   copy of the shared tokenizer
    <out>/prep_info.json        settings and statistics
Then: python -m transformer.train --processed-dir <out> ...  (generate.py finds the folder
from the checkpoint).

Steps
  sustain (default on; --no-sustain): notes last until the pedal lifts, as heard.
  --retime beats (default) | none: beat-track each performance and put its beats on quarter
      notes, with an estimated 3/4 or 4/4 meter, so REMI bars and positions are musical.
  --tempo bar (default) | steady: with re-timing, keep the local tempo of every bar (REMI
      Tempo tokens, so playback follows the performer's tempo bar by bar), or flatten the
      piece to one tempo (rubato lost).
Pieces where beat tracking fails (too few notes or beats) keep the original timing.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

SPLITS = ("train", "validation", "test")
_W = {}                      # per-worker state


def _init(root, out_rel, tok_path, sustain, retime_mode, tempo, meter):
    from miditok import REMI
    _W.update(root=Path(root), out_rel=Path(out_rel), tok=REMI(params=Path(tok_path)),
              sustain=sustain, retime=retime_mode, tempo=tempo, meter=meter)


def _convert(row: dict) -> dict:
    """One performance: MIDI -> steps -> REMI ids written to <out>/remi/<sample_id>.json."""
    import mido
    from symusic import Score
    from .expressive import apply_sustain, retime
    root, tok = _W["root"], _W["tok"]
    res = {"sample_id": row["sample_id"], "ok": False}
    try:
        path = root / row["midi_path"]
        if not _W["sustain"] and _W["retime"] == "none":
            score = Score(str(path))                          # identical to the shared data
        else:
            mid = mido.MidiFile(str(path))
            if _W["sustain"]:
                mid, st = apply_sustain(mid)
                res.update(notes=st["notes"], extended=st["extended"], restruck=st["restruck"])
            if _W["retime"] == "beats":
                mid, info = retime(mid, meter=_W["meter"], tempo_map=_W["tempo"] == "bar")
                res["retimed"] = bool(info.get("retimed"))
                if res["retimed"]:
                    bb = np.asarray(info["bar_bpm"], dtype=float)
                    res.update(meter=int(info["meter"]), bpm=float(info["bpm"]),
                               bar_tempo_std_pct=float(np.std(np.log(bb)) * 100) if len(bb) > 1 else 0.0)
            buf = io.BytesIO()
            mid.save(file=buf)
            score = Score.from_midi(buf.getvalue())
        seq = tok.encode(score)
        if not seq.ids or not any(t.startswith("Pitch_") for t in seq.tokens):
            raise ValueError("no piano pitch tokens after tokenization")
        rel = _W["out_rel"] / "remi" / f"{row['sample_id']}.json"
        (root / rel).write_text(json.dumps({"ids": seq.ids, "are_ids_encoded": seq.are_ids_encoded}),
                                encoding="utf-8")
        res.update(ok=True, remi_path=rel.as_posix(), n_tokens=len(seq.ids),
                   n_tempo_tokens=sum(t.startswith("Tempo_") for t in seq.tokens))
    except Exception as e:                                      # unreadable or degenerate file
        res["error"] = repr(e)
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data-root", default=".", help="repo root (holds data/processed and data/raw)")
    p.add_argument("--base", default="data/processed", help="shared preprocessing output, relative to --data-root")
    p.add_argument("--out", required=True, help="output folder, relative to --data-root (e.g. data/processed_expressive)")
    p.add_argument("--no-sustain", action="store_true")
    p.add_argument("--retime", choices=["beats", "none"], default="beats")
    p.add_argument("--tempo", choices=["bar", "steady"], default="bar", help="with --retime beats")
    p.add_argument("--meter", choices=["auto", "3", "4"], default="auto")
    p.add_argument("--splits", nargs="+", default=list(SPLITS))
    p.add_argument("--workers", type=int, default=0, help="0 = all CPUs")
    p.add_argument("--max-pieces", type=int, default=0, help="debug: first N valid pieces per split")
    a = p.parse_args(argv)

    root = Path(a.data_root)
    base, out_rel = Path(a.base), Path(a.out)
    if out_rel.resolve() == base.resolve() or (root / out_rel).resolve() == (root / base).resolve():
        p.error("--out must differ from --base")
    tok_path = root / base / "remi" / "tokenizer.json"
    if not tok_path.exists():
        p.error(f"{tok_path} not found: run the shared preprocessing first")
    (root / out_rel / "remi").mkdir(parents=True, exist_ok=True)
    shutil.copy(tok_path, root / out_rel / "remi" / "tokenizer.json")

    frames, jobs = {}, []
    for split in a.splits:
        df = pd.read_csv(root / base / f"{split}.csv", encoding="utf-8-sig")
        frames[split] = df
        valid = df[df["remi_valid"].astype(str).str.lower().eq("true")]
        if a.max_pieces:
            valid = valid.head(a.max_pieces)
        jobs += [{"sample_id": r.sample_id, "midi_path": r.midi_path} for r in valid.itertuples()]
    missing = [j["midi_path"] for j in jobs if not (root / j["midi_path"]).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} raw MIDI files missing (e.g. {missing[0]}); "
                         "download MAESTRO's MIDI into data/raw first")

    workers = a.workers or os.cpu_count() or 1
    steps = (["sustain"] if not a.no_sustain else []) + \
            ([f"retime beats ({a.tempo} tempo)"] if a.retime == "beats" else [])
    print(f"{len(jobs)} performances, {workers} workers; steps: {', '.join(steps) or 'none'}", flush=True)
    t0, results = time.time(), {}
    init = (str(root), str(out_rel), str(tok_path), not a.no_sustain, a.retime, a.tempo, a.meter)
    with Pool(workers, initializer=_init, initargs=init) as pool:
        for i, r in enumerate(pool.imap_unordered(_convert, jobs, chunksize=4), 1):
            results[r["sample_id"]] = r
            if i % 50 == 0 or i == len(jobs):
                el = time.time() - t0
                print(f"  {i}/{len(jobs)} done, {el / 60:.1f} min elapsed, "
                      f"~{el / i * (len(jobs) - i) / 60:.1f} min left", flush=True)

    for split, df in frames.items():
        df = df.copy()
        res = [results.get(sid) for sid in df["sample_id"]]     # None: invalid in base or not selected
        get = lambda key, default="": [r.get(key, default) if r else default for r in res]
        df["base_remi_path"] = df["remi_path"]
        df["remi_valid"] = pd.Series([bool(r and r["ok"]) for r in res], index=df.index, dtype=object)
        df["remi_path"] = pd.Series(get("remi_path"), index=df.index, dtype=object)
        df["remi_token_count"] = pd.Series(get("n_tokens", pd.NA), index=df.index, dtype="Int64")
        df["prep_retimed"] = pd.Series(get("retimed"), index=df.index, dtype=object)
        df["prep_meter"] = pd.Series(get("meter"), index=df.index, dtype=object)
        df["prep_bpm"] = pd.Series([round(r["bpm"], 1) if r and "bpm" in r else "" for r in res],
                                   index=df.index, dtype=object)
        df["prep_error"] = pd.Series(get("error"), index=df.index, dtype=object)
        df.to_csv(root / out_rel / f"{split}.csv", index=False, encoding="utf-8-sig")

    ok = [r for r in results.values() if r["ok"]]
    base_tokens = sum(int(v) for df in frames.values() for v in
                      df.loc[df["sample_id"].isin([r["sample_id"] for r in ok]), "remi_token_count"].dropna())
    new_tokens = sum(r["n_tokens"] for r in ok)
    notes = sum(r.get("notes", 0) for r in ok)
    retimed = [r for r in ok if r.get("retimed")]
    info = {
        "args": vars(a), "steps": steps, "minutes": round((time.time() - t0) / 60, 1),
        "performances": len(jobs), "converted": len(ok),
        "failed": {r["sample_id"]: r["error"] for r in results.values() if not r["ok"]},
        "tokens_vs_base": round(new_tokens / base_tokens, 3) if base_tokens else None,
        "tempo_tokens_per_piece_median": float(np.median([r["n_tempo_tokens"] for r in ok])) if ok else None,
    }
    if not a.no_sustain:
        info["sustain"] = {"notes": notes,
                           "share_extended_by_pedal": round(sum(r.get("extended", 0) for r in ok) / max(1, notes), 3),
                           "share_restruck": round(sum(r.get("restruck", 0) for r in ok) / max(1, notes), 3)}
    if a.retime == "beats":
        info["retime"] = {
            "share_retimed": round(len(retimed) / max(1, len(ok)), 3),
            "meter": dict(Counter(f"{r['meter']}/4" for r in retimed)),
            "bpm_median": round(float(np.median([r["bpm"] for r in retimed])), 1) if retimed else None,
            "within_piece_bar_tempo_std_pct_median":
                round(float(np.median([r["bar_tempo_std_pct"] for r in retimed])), 1) if retimed else None,
        }
    (root / out_rel / "prep_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps({k: v for k, v in info.items() if k not in ("args", "failed")}, indent=2))
    if info["failed"]:
        print(f"{len(info['failed'])} performances failed (see prep_info.json); they are marked remi_valid=False")


if __name__ == "__main__":
    main()

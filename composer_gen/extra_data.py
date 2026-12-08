"""Extra training data from Aria-MIDI (Bradshaw & Colton, ICLR 2025).

Produces two sets of `data.Piece`, tokenized with the SAME REMI tokenizer as MAESTRO:

  pretrain  ~N files of solo piano by composers other than the named four and the
            held-out composer. Style-free (style = UNLABELLED) for pretraining one base model.
  finetune  every usable file tagged with one of the named composers, to enlarge
            their training data (split = "train", style = index in `named`).

Leakage guards (applied to both sets):
  1. Held-out composer: any file whose composer tag mentions them is dropped, and
     pretraining only draws from files WITH a composer tag, so untagged held-out
     recordings cannot slip in. Files whose catalog number looks like a Searle /
     Raabe number (S. / LW / R.) are dropped too.
  2. MAESTRO validation/test works: dropped by (composer, catalog number) match.
  3. Content check: every kept segment is compared with each MAESTRO validation/test
     work and each held-out-composer work using DISTINCTIVE pitch n-grams (ones that
     don't also occur in MAESTRO train music). The threshold is calibrated on MAESTRO
     itself (noisy re-performances of the same work vs different works), so it
     catches matches the metadata misses.

Everything is resumable: tokenized shards and manifests are cached in `cache_dir`.

    cfg = ExtraDataConfig(root="/content/aria", cache_dir=".../extra_data")
    out = build_extra_data(cfg, maestro_pieces)
"""
from __future__ import annotations

import json
import pickle
import re
import subprocess
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as D

ARIA_REPO = "loubb/aria-midi"
ARIA_FILE = "aria-midi-v1-{subset}-ext.tar.gz"
NAMED_COMPOSERS = ["Johann Sebastian Bach", "Wolfgang Amadeus Mozart", "Frédéric Chopin", "Claude Debussy"]
UNLABELLED = -2          # style id for pretraining pieces (no composer label is used)
UID_OFFSET = 1_000_000   # keeps uids distinct from MAESTRO's


@dataclass
class ExtraDataConfig:
    root: str = "/content/aria"                 # local disk: download + extract here
    cache_dir: str = "extra_data"               # Drive: manifests + tokenized shards
    subset: str = "deduped"                     # deduped (2.0 GB) | pruned (5.4 GB) | ext (8.5 GB)
    named: list = field(default_factory=lambda: list(NAMED_COMPOSERS))
    held_out: str = "Franz Liszt"
    n_pretrain_files: int = 30_000              # ~250-300M tokens at MAESTRO density
    pretrain_val_frac: float = 0.02             # files held back for pretraining early stopping
    min_segment_score: float | None = 0.9       # Aria audio-quality score; None = keep all
    min_tokens: int = 600                       # same floor as MAESTRO tokenization
    ngram: int = 8                              # pitch n-gram length for the content check
    overlap_threshold: float | None = None      # None = calibrate on MAESTRO
    seed: int = 0
    workers: int = 1
    shard_size: int = 2000


# =========================================================================== names
def _norm(s) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    if isinstance(s, (list, tuple)):
        s = " / ".join(map(str, s))
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9/&]+", " ", s.lower()).strip()


# Pianist-arrangers whose name next to a composer means "transcription", not the original.
_ARRANGERS = {"busoni", "godowsky", "siloti", "tausig", "kempff", "hess", "petri", "cziffra",
              "horowitz", "rachmaninoff", "rachmaninov", "feinberg", "grainger", "saint saens",
              "bizet", "gieseking", "friedman", "volodos", "arr", "arranged", "transcr",
              "transcription", "transcribed", "after"}
_NOT_JS_BACH = {"carl", "philipp", "philip", "emanuel", "cpe", "christian", "friedemann",
                "christoph", "wilhelm", "jc", "wf"}


def _surname(full: str) -> str:
    toks = _norm(full).split()
    return toks[-1] if toks else ""


def classify_composer(raw, named: list[str], held_out: str) -> tuple[str, str | None]:
    """Returns (kind, canonical) with kind in
    'held_out' | 'named' | 'mixed_named' | 'other' | 'untagged'."""
    s = _norm(raw)
    if not s:
        return "untagged", None
    toks = set(s.replace("/", " ").replace("&", " ").split())
    if _surname(held_out) in toks or _surname(held_out) in s:
        return "held_out", held_out
    hits = []
    for full in named:
        sur = _surname(full)
        if sur not in toks:
            continue
        if sur == "bach" and toks & _NOT_JS_BACH:
            continue
        if sur == "mozart" and toks & {"leopold", "xaver"}:
            continue
        hits.append(full)
    if hits:
        arranged = bool(toks & _ARRANGERS) or "/" in s or "&" in s or " and " in f" {s} "
        if len(hits) == 1 and not arranged:
            return "named", hits[0]
        return "mixed_named", None
    return "other", None


# =========================================================================== catalog numbers
_CATALOG = [
    ("op", r"\b(?:op|opus)\s*(\d+)"),
    ("bwv", r"\bbwv\s*(\d+)"),
    ("k", r"\b(?:kv|k)\s*(\d+)"),
    ("l", r"\b(?:l|cd)\s*(\d+)"),
    ("s", r"\b(?:s|lw|r)\s*(\d+)"),
    ("d", r"\bd\s*(\d+)"),
    ("hob", r"\bhob\s*[a-z]*\s*(\d+)"),
    ("b", r"\b(?:b|kk)\s*(\d+)"),
]
_SEARLE = re.compile(r"^\s*(?:s|lw|r)\s*\d+")


def catalog_keys(text) -> set[tuple[str, int]]:
    s = _norm(text)
    out = set()
    for name, pat in _CATALOG:
        for m in re.finditer(pat, s):
            out.add((name, int(m.group(1))))
    return out


def looks_like_held_out_catalog(opus) -> bool:
    """Searle (S.), Raabe (R.) or LW numbers are Liszt-specific catalogues."""
    return bool(_SEARLE.match(_norm(opus)))


def protected_works(maestro_pieces: list) -> set[tuple[str, str, int]]:
    """(surname, catalog, number) of every MAESTRO validation/test work and every
    held-out-composer work (any split)."""
    keys = set()
    for p in maestro_pieces:
        if p.split in ("validation", "test") or p.style == -1:
            sur = _surname(p.composer.split("/")[0])
            for cat, num in catalog_keys(p.title):
                keys.add((sur, cat, num))
    return keys


# =========================================================================== content check
def pitch_seq(ids: np.ndarray, vocab: D.Vocab) -> np.ndarray:
    pitch = np.full(vocab.size, -1, dtype=np.int64)
    for i, p in vocab.pitch_of.items():
        pitch[i] = p
    seq = pitch[ids.astype(np.int64)]
    return seq[seq >= 0]


def ngram_hashes(pitches: np.ndarray, n: int) -> np.ndarray:
    """Unique int64 hashes of pitch n-grams (base-128 positional code, exact for n <= 8)."""
    if len(pitches) < n:
        return np.zeros(0, dtype=np.int64)
    w = np.lib.stride_tricks.sliding_window_view(pitches.astype(np.int64), n)
    return np.unique(w @ (128 ** np.arange(n, dtype=np.int64)))


def _perturb(pitches: np.ndarray, err: float, rng) -> np.ndarray:
    """Imitates transcription noise: drops and inserts ~err of notes, swaps neighbours."""
    if err <= 0:
        return pitches
    q = pitches[rng.random(len(pitches)) > err]
    ins = rng.integers(0, len(q) + 1, size=int(err * len(pitches)))
    q = np.insert(q, ins, rng.integers(36, 96, size=len(ins)))
    sw = np.flatnonzero(rng.random(len(q) - 1) < err)
    q[sw], q[sw + 1] = q[sw + 1], q[sw].copy()
    return q


@dataclass
class OverlapIndex:
    """Distinctive pitch n-grams of each protected work (n-grams that also occur in >= 2
    background pieces are removed, so shared scales/arpeggios don't count). A segment's
    score is the largest fraction of its n-grams found in any single protected work."""
    hashes: np.ndarray       # sorted
    owner: np.ndarray        # work id per hash
    n_works: int
    threshold: float = 1.0
    calibration: dict = field(default_factory=dict)

    def score(self, h: np.ndarray) -> float:
        if len(h) == 0 or len(self.hashes) == 0:
            return 0.0
        lo = np.searchsorted(self.hashes, h, "left")
        cnt = np.searchsorted(self.hashes, h, "right") - lo
        tot = int(cnt.sum())
        if tot == 0:
            return 0.0
        pos = np.repeat(lo, cnt) + np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        return float(np.bincount(self.owner[pos], minlength=self.n_works).max() / len(h))


def _index(work_hashes: list[np.ndarray], common: np.ndarray) -> OverlapIndex:
    H, O = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)]
    for w, h in enumerate(work_hashes):
        h = np.setdiff1d(h, common, assume_unique=False)
        H.append(h)
        O.append(np.full(len(h), w, np.int64))
    H, O = np.concatenate(H), np.concatenate(O)
    o = np.argsort(H, kind="stable")
    return OverlapIndex(H[o], O[o], len(work_hashes))


def containment(h: np.ndarray, ref_sorted: np.ndarray) -> float:
    """Fraction of a segment's n-grams that occur in a sorted reference set."""
    if len(h) == 0 or len(ref_sorted) == 0:
        return 0.0
    i = np.searchsorted(ref_sorted, h).clip(max=len(ref_sorted) - 1)
    return float((ref_sorted[i] == h).mean())


def build_overlap_index(maestro_pieces, vocab: D.Vocab, n: int, threshold: float | None,
                        seed: int = 0, sim_err: float = 0.07, seg_notes: int = 2000) -> OverlapIndex:
    """Protected works = MAESTRO validation/test + every held-out-composer piece.
    Background = 80% of the other MAESTRO train recordings; the other 20% are negatives.

    Calibration (threshold=None), on MAESTRO only:
      positives: one recording of a protected work with >= 2 recordings, perturbed with
                 `sim_err` transcription-like noise and cut to a `seg_notes` segment,
                 scored against an index built WITHOUT that recording.
      negatives: held-back train recordings (different works by the official split).
    Threshold = 99.5th percentile of negatives (~0.5% of clean data lost)."""
    rng = np.random.default_rng(seed)
    prot = [p for p in maestro_pieces if p.split in ("validation", "test") or p.style == -1]
    train = [p for p in maestro_pieces if p.split == "train" and p.style != -1]
    order = rng.permutation(len(train))
    n_neg = min(300, len(train) // 5)
    negs, bg = [train[i] for i in order[:n_neg]], [train[i] for i in order[n_neg:]]

    P = [pitch_seq(p.ids, vocab) for p in prot]
    PH = [ngram_hashes(x, n) for x in P]
    allbg = np.concatenate([ngram_hashes(pitch_seq(p.ids, vocab), n) for p in bg] or [np.zeros(0, np.int64)])
    u, c = np.unique(allbg, return_counts=True)
    common = u[c >= 2]

    works: dict = {}
    for k, p in enumerate(prot):
        works.setdefault((p.composer, p.title), []).append(k)
    keys = list(works)

    def work_hashes(skip=None):
        return [np.unique(np.concatenate([PH[k] for k in works[w] if k != skip] or [np.zeros(0, np.int64)]))
                for w in keys]

    idx = _index(work_hashes(), common)
    calib = {}
    if threshold is None:
        def seg(x):
            if len(x) <= seg_notes:
                return x
            s = int(rng.integers(0, len(x) - seg_notes))
            return x[s:s + seg_notes]
        neg = [idx.score(ngram_hashes(_perturb(seg(pitch_seq(p.ids, vocab)), sim_err, rng), n))
               for p in negs]
        pos = []
        multi = [w for w in keys if len(works[w]) >= 2]
        for w in [multi[i] for i in rng.permutation(len(multi))[:40]]:
            k = works[w][0]
            loo = _index(work_hashes(skip=k), common)
            pos.append(loo.score(ngram_hashes(_perturb(seg(P[k]), sim_err, rng), n)))
        threshold = float(np.percentile(neg, 99.5)) if neg else 0.05
        threshold = max(threshold, 5e-3)
        calib = {"n_pos": len(pos), "n_neg": len(neg), "sim_err": sim_err,
                 "pos_median": float(np.median(pos)) if pos else None,
                 "pos_p10": float(np.percentile(pos, 10)) if pos else None,
                 "neg_median": float(np.median(neg)) if neg else None,
                 "neg_p99_5": threshold,
                 "pos_recall_at_threshold": float(np.mean(np.array(pos) >= threshold)) if pos else None}
    idx.threshold, idx.calibration = float(threshold), calib
    return idx


# =========================================================================== Aria download
def download_aria(cfg: ExtraDataConfig) -> Path:
    """Downloads and extracts the tarball to local disk. Returns the extract dir."""
    root = Path(cfg.root)
    out = root / cfg.subset
    if next(out.rglob("metadata.json"), None) is not None and (out / ".extracted").is_file():
        return out
    root.mkdir(parents=True, exist_ok=True)
    fname = ARIA_FILE.format(subset=cfg.subset)
    tar = root / fname
    if not tar.exists():
        print(f"downloading {fname} from {ARIA_REPO} ...")
        try:
            from huggingface_hub import hf_hub_download
            hf_hub_download(ARIA_REPO, fname, repo_type="dataset", local_dir=str(root))
        except ImportError:
            import urllib.request
            pending = tar.with_suffix(".gz.part")
            urllib.request.urlretrieve(
                f"https://huggingface.co/datasets/{ARIA_REPO}/resolve/main/{fname}", pending)
            pending.replace(tar)
    out.mkdir(parents=True, exist_ok=True)
    print("extracting ...")
    subprocess.run(["tar", "-xzf", str(tar), "-C", str(out)], check=True)
    (out / ".extracted").touch()
    return out


_STEM = re.compile(r"^(\d+)_(\d+)$")


def load_aria_index(extract_dir: Path) -> pd.DataFrame:
    """One row per MIDI segment with its file's metadata."""
    metas = sorted(Path(extract_dir).rglob("metadata.json"))
    assert metas, f"no metadata.json under {extract_dir}"
    meta = json.loads(metas[0].read_text())
    rows = []
    for path in Path(extract_dir).rglob("*.mid"):
        m = _STEM.match(path.stem)
        if not m:
            continue
        fid, seg = m.group(1), m.group(2)
        entry = meta.get(fid) or meta.get(str(int(fid))) or {}
        md = entry.get("metadata") or {}
        scores = entry.get("audio_scores") or {}
        score = scores.get(seg, scores.get(str(int(seg))))
        rows.append({"file_id": fid, "segment": int(seg), "path": str(path),
                     "composer_raw": md.get("composer"), "opus": md.get("opus"),
                     "piece_number": md.get("piece_number"), "genre": md.get("genre"),
                     "form": md.get("form"), "score": score})
    df = pd.DataFrame(rows)
    print(f"aria index: {len(df):,} segments from {df.file_id.nunique():,} files "
          f"({len(meta):,} metadata entries)")
    return df


# =========================================================================== selection
def select_files(df: pd.DataFrame, cfg: ExtraDataConfig, protected: set) -> pd.DataFrame:
    """Adds columns kind / canonical / decision / reason. decision in
    {'finetune', 'pretrain', 'pretrain_val', 'drop'}."""
    df = df.copy()
    cls = df.composer_raw.map(lambda r: classify_composer(r, cfg.named, cfg.held_out))
    df["kind"] = [c[0] for c in cls]
    df["canonical"] = [c[1] for c in cls]
    df["decision"], df["reason"] = "candidate", ""

    def drop(mask, why):
        m = mask & (df.decision == "candidate")
        df.loc[m, ["decision", "reason"]] = ["drop", why]

    drop(df.kind == "held_out", "held-out composer tag")
    drop(df.opus.map(looks_like_held_out_catalog), "held-out catalogue number")
    surn = df.composer_raw.map(lambda r: _surname(_norm(r).split("/")[0]) if _norm(r) else "")
    cats = (df.opus.map(catalog_keys))
    hit = [any((s, c, n) in protected for c, n in ks) for s, ks in zip(surn, cats)]
    drop(pd.Series(hit, index=df.index), "MAESTRO val/test or held-out work")
    if cfg.min_segment_score is not None:
        sc = pd.to_numeric(df.score, errors="coerce")
        drop(sc.notna() & (sc < cfg.min_segment_score), f"audio score < {cfg.min_segment_score}")
    drop(df.kind == "untagged", "no composer tag (cannot rule out held-out)")
    drop(df.kind == "mixed_named", "named composer arranged/joint credit")

    df.loc[(df.decision == "candidate") & (df.kind == "named"), "decision"] = "finetune"
    # Named composers go to `finetune` only (as GnM keeps target composers out of pretraining).
    pool = (df.decision == "candidate") & (df.kind == "other")
    files = np.array(sorted(df.loc[pool, "file_id"].unique()))
    rng = np.random.default_rng(cfg.seed)
    chosen = rng.choice(files, size=min(cfg.n_pretrain_files, len(files)), replace=False)
    n_val = max(1, int(round(len(chosen) * cfg.pretrain_val_frac))) if len(chosen) else 0
    val_ids, tr_ids = set(chosen[:n_val]), set(chosen[n_val:])
    cand = df.decision == "candidate"
    df.loc[cand & df.file_id.isin(tr_ids), "decision"] = "pretrain"
    df.loc[cand & df.file_id.isin(val_ids), "decision"] = "pretrain_val"
    df.loc[df.decision == "candidate", ["decision", "reason"]] = ["drop", "not sampled for pretraining"]
    return df


# =========================================================================== tokenization
_TOK = None


def _init_worker():
    global _TOK
    _TOK = D.build_tokenizer()


def _encode(path: str):
    try:
        seq = _TOK.encode(D._load_score(Path(path)))
        return np.asarray((seq[0] if isinstance(seq, list) else seq).ids, dtype=np.int16), ""
    except Exception as e:                                   # corrupt/empty MIDI
        return None, f"{type(e).__name__}: {e}"[:200]


def tokenize_rows(rows: pd.DataFrame, shard_dir: Path, tag: str, shard_size: int,
                  workers: int) -> list[tuple[int, np.ndarray | None, str]]:
    """Tokenizes rows (index preserved) in cached shards. Returns (row_index, ids, error)."""
    from multiprocessing import Pool
    shard_dir.mkdir(parents=True, exist_ok=True)
    out = []
    idx, paths = rows.index.to_numpy(), rows.path.to_numpy()
    n_shards = (len(rows) + shard_size - 1) // shard_size
    for s in range(n_shards):
        f = shard_dir / f"{tag}_{s:04d}.pkl"
        if f.exists():
            out.extend(pickle.loads(f.read_bytes()))
            continue
        sl = slice(s * shard_size, (s + 1) * shard_size)
        if workers > 1:
            with Pool(workers, initializer=_init_worker) as pool:
                res = pool.map(_encode, paths[sl], chunksize=16)
        else:
            _init_worker()
            res = [_encode(p) for p in paths[sl]]
        part = [(int(i), ids, err) for i, (ids, err) in zip(idx[sl], res)]
        f.write_bytes(pickle.dumps(part))
        out.extend(part)
        print(f"  {tag}: shard {s + 1}/{n_shards}")
    return out


def _title(r) -> str:
    canon = r.canonical if isinstance(r.canonical, str) else ""
    bits = [canon or _norm(r.composer_raw) or "unknown"]
    if isinstance(r.opus, str) and r.opus:
        bits.append(r.opus)
    if r.piece_number is not None and not (isinstance(r.piece_number, float) and np.isnan(r.piece_number)):
        bits.append(f"No. {r.piece_number}")
    if len(bits) == 1:
        bits.append(f"file {r.file_id}")
    return "aria: " + " | ".join(map(str, bits))


# =========================================================================== main entry
def check_tokenizer_matches(maestro_pieces, maestro_csv: Path | None, n: int = 3) -> str:
    """Re-tokenizes the first MAESTRO files and compares with the cached pieces, to make
    sure this tokenizer is the one the existing run used."""
    if maestro_csv is None:
        return "skipped (no MAESTRO csv)"
    df = pd.read_csv(maestro_csv)
    tok = D.build_tokenizer()
    got = []
    for r in df.itertuples():
        seq = tok.encode(D._load_score(Path(maestro_csv).parent / r.midi_filename))
        ids = np.asarray((seq[0] if isinstance(seq, list) else seq).ids, dtype=np.int16)
        if len(ids) >= 600:
            got.append(ids)
        if len(got) == n:
            break
    by_len: dict = {}
    for p in maestro_pieces:
        by_len.setdefault(len(p.ids), []).append(p.ids)
    for a in got:
        if not any(np.array_equal(a, b) for b in by_len.get(len(a), [])):
            raise AssertionError("tokenizer mismatch with cached MAESTRO pieces: rebuild the "
                                 "tokenizer with the run's settings before continuing")
    return f"ok ({n} MAESTRO files re-tokenized identically)"


def build_extra_data(cfg: ExtraDataConfig, maestro_pieces: list,
                     maestro_csv: str | None = None) -> dict:
    cache = Path(cfg.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "extra_config.json").write_text(json.dumps(asdict(cfg), indent=2))
    final = cache / "extra_pieces.pkl"
    if final.exists():
        print("extra data already built:", final)
        with open(final, "rb") as f:
            return pickle.load(f)

    tok = D.build_tokenizer()
    vocab = D.Vocab.from_tokenizer(tok)
    print("tokenizer check:", check_tokenizer_matches(maestro_pieces, Path(maestro_csv) if maestro_csv else None))

    # 1. index + metadata filters
    man_path = cache / "aria_manifest.csv"
    if man_path.exists():
        df = pd.read_csv(man_path, dtype={"file_id": str})
    else:
        ext = download_aria(cfg)
        df = select_files(load_aria_index(ext), cfg, protected_works(maestro_pieces))
        df.to_csv(man_path, index=False)
    print(df.groupby(["decision", "reason"]).size().rename("segments").to_string())

    # 2. tokenize kept segments
    keep = df[df.decision.isin(["finetune", "pretrain", "pretrain_val"])]
    res = tokenize_rows(keep, cache / "shards", cfg.subset, cfg.shard_size, cfg.workers)

    # 3. content check vs MAESTRO val/test + held-out works
    oi = build_overlap_index(maestro_pieces, vocab, cfg.ngram, cfg.overlap_threshold, cfg.seed)
    print("overlap threshold:", round(oi.threshold, 4), oi.calibration)
    (cache / "overlap_calibration.json").write_text(json.dumps(
        {"threshold": oi.threshold, **oi.calibration}, indent=2))

    sid = {c: i for i, c in enumerate(cfg.named)}
    out = {"finetune": [], "pretrain": [], "pretrain_val": []}
    df["tokens"], df["overlap"] = 0, np.nan
    for k, (i, ids, err) in enumerate(res):
        r = df.loc[i]
        if ids is None:
            df.loc[i, ["decision", "reason"]] = ["drop", f"tokenize failed: {err}"]
            continue
        df.loc[i, "tokens"] = len(ids)
        if len(ids) < cfg.min_tokens:
            df.loc[i, ["decision", "reason"]] = ["drop", f"< {cfg.min_tokens} tokens"]
            continue
        ov = oi.score(ngram_hashes(pitch_seq(ids, vocab), cfg.ngram))
        df.loc[i, "overlap"] = ov
        if ov >= oi.threshold:
            df.loc[i, ["decision", "reason"]] = ["drop", "content matches MAESTRO val/test or held-out"]
            continue
        group = r.decision
        style = sid[r.canonical] if group == "finetune" else UNLABELLED
        split = "train" if group == "finetune" else group
        composer = r.canonical if group == "finetune" else (_norm(r.composer_raw) or "unknown")
        out[group].append(D.Piece(ids, np.flatnonzero(ids == vocab.bar), composer,
                                  style, split, _title(r), uid=UID_OFFSET + k))
    df.to_csv(cache / "aria_manifest_final.csv", index=False)

    stats = extra_data_stats(out, maestro_pieces, cfg.named)
    stats.to_csv(cache / "extra_data_stats.csv", index=False)
    print(stats.to_string(index=False))
    with open(final, "wb") as f:                      # streamed: no second in-memory copy
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    return out


def extra_data_stats(out: dict, maestro_pieces: list, named: list[str]) -> pd.DataFrame:
    rows = []
    for c in named:
        m = [p for p in maestro_pieces if p.split == "train" and p.composer == c]
        a = [p for p in out["finetune"] if p.composer == c]
        rows.append({"set": "finetune", "composer": c,
                     "maestro_recordings": len(m), "maestro_works": len({p.title for p in m}),
                     "maestro_tokens_M": round(sum(len(p.ids) for p in m) / 1e6, 2),
                     "aria_segments": len(a), "aria_works": len({p.title for p in a}),
                     "aria_tokens_M": round(sum(len(p.ids) for p in a) / 1e6, 2)})
    for g in ("pretrain", "pretrain_val"):
        ps = out[g]
        rows.append({"set": g, "composer": "(other composers)", "aria_segments": len(ps),
                     "aria_works": len({p.title for p in ps}),
                     "aria_tokens_M": round(sum(len(p.ids) for p in ps) / 1e6, 2)})
    return pd.DataFrame(rows)


# =========================================================================== token store (v3)
STORE_GROUPS = ("finetune", "pretrain", "pretrain_val")


def finish_cached_preprocessing(cfg: ExtraDataConfig, maestro_pieces: list) -> None:
    """Use the final manifest, finish from cached shards, or prepare a fresh Aria cache."""
    cache = Path(cfg.cache_dir)
    saved_path = cache / "extra_config.json"
    if saved_path.is_file():
        saved = json.loads(saved_path.read_text(encoding="utf-8"))
        for key in ("named", "held_out", "subset", "seed"):
            if saved[key] != getattr(cfg, key):
                raise ValueError(f"Aria cache {key} does not match the run: {cache}")
    if (cache / "aria_manifest_final.csv").is_file():
        return

    if (cache / "extra_pieces.pkl").exists():
        raise FileNotFoundError(f"Missing final manifest in {cache}; use a complete cache "
                                "or a separate directory to rebuild it.")

    manifest = cache / "aria_manifest.csv"
    if manifest.is_file():
        if not saved_path.is_file():
            raise FileNotFoundError(f"Missing original Aria settings: {saved_path}")
        rows = pd.read_csv(manifest, usecols=["decision", "path"])
        selected = rows[rows.decision.isin(STORE_GROUPS)]
        size = saved["shard_size"]
        missing = []
        for i, start in enumerate(range(0, len(selected), size)):
            shard = cache / "shards" / f"{cfg.subset}_{i:04d}.pkl"
            # A local run can regenerate incomplete shards from its original MIDI.
            if not shard.is_file() and not all(
                Path(p).is_file() for p in selected.path.iloc[start:start + size]
            ):
                missing.append(shard.name)
        if missing:
            raise FileNotFoundError(f"Missing tokenized shards in {cache / 'shards'}: "
                                    f"{', '.join(missing)}")
        # Saved paths may refer to Colab/Drive; only the cached row indices are reused.
        saved.update(root=cfg.root, cache_dir=cfg.cache_dir, workers=cfg.workers)
        cfg = ExtraDataConfig(**saved)
    build_extra_data(cfg, maestro_pieces)


def token_store_ready(store: Path) -> bool:
    if not (store / "index.pkl").is_file():
        return False
    missing = [name for name in ("tokens.npy", "bars.npy") if not (store / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete token store in {store}: {', '.join(missing)}")
    return True


def build_token_store(cache_dir, store_dir, named: list[str], ft_tokens_per_composer=40e6,
                      pretrain_tokens=250e6, pretrain_val_tokens=5e6, seed=0,
                      subset="deduped") -> Path:
    """Low-memory version of the extra data for training.

    Reads the tokenized shards and the final manifest written by build_extra_data one
    shard at a time (never the whole set), keeps whole files at random up to the token
    caps, and writes ONE contiguous int16 token file + bar positions + a small index.
    `load_token_store` memory-maps it, so RAM use no longer grows with the data size.

    Caps: training only sees ~(steps x batch x 1024) tokens, e.g. 8000 x 16 x 1024 = 131M
    for a fine-tune (~26M per named composer at named_frac=0.8), so more data than the
    caps can't be used anyway."""
    cache, store = Path(cache_dir), Path(store_dir)
    if token_store_ready(store):
        return store
    store.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(cache / "aria_manifest_final.csv", dtype={"file_id": str}, low_memory=False)
    keep = man[man.decision.isin(STORE_GROUPS)]
    rng = np.random.default_rng(seed)

    def cap(rows, limit):
        files = rows.groupby("file_id").tokens.sum()
        files = files.iloc[rng.permutation(len(files))]
        take = files.index[(files.cumsum() - files) < limit]   # whole files until the cap
        return rows[rows.file_id.isin(set(take))]

    parts = [cap(keep[(keep.decision == "finetune") & (keep.canonical == c)], ft_tokens_per_composer)
             for c in named]
    parts += [cap(keep[keep.decision == "pretrain"], pretrain_tokens),
              cap(keep[keep.decision == "pretrain_val"], pretrain_val_tokens)]
    sel = pd.concat(parts)
    want = {int(i): r for i, r in zip(sel.index, sel.itertuples())}
    total = int(sel.tokens.sum())
    print(f"token store: {len(sel):,} segments, {total / 1e6:.0f}M tokens "
          f"({total * 2 / 2**30:.2f} GB on disk)")

    vocab = D.Vocab.from_tokenizer(D.build_tokenizer())
    sid = {c: i for i, c in enumerate(named)}
    tok = np.lib.format.open_memmap(store / "tokens.npy", mode="w+", dtype=np.int16, shape=(total,))
    bars_all, idx = [], {k: [] for k in ("offset", "length", "bar_offset", "bar_length", "group",
                                         "composer", "style", "title")}
    off = boff = 0
    shards = sorted((cache / "shards").glob(f"{subset}_*.pkl"))
    assert shards, f"no shards in {cache / 'shards'}"
    for f in shards:
        with open(f, "rb") as fh:
            part = pickle.load(fh)
        for i, ids, _err in part:
            r = want.pop(int(i), None)
            if r is None or ids is None:
                continue
            n = len(ids)
            assert n == r.tokens, f"row {i}: shard has {n} tokens, manifest {r.tokens}"
            tok[off:off + n] = ids
            b = np.flatnonzero(ids == vocab.bar).astype(np.int32)
            bars_all.append(b)
            group = r.decision
            idx["offset"].append(off); idx["length"].append(n)
            idx["bar_offset"].append(boff); idx["bar_length"].append(len(b))
            idx["group"].append(group)
            idx["composer"].append(r.canonical if group == "finetune" else (_norm(r.composer_raw) or "unknown"))
            idx["style"].append(sid[r.canonical] if group == "finetune" else UNLABELLED)
            idx["title"].append(_title(r))
            off += n
            boff += len(b)
        del part
        print(f"  {f.name}: {off / 1e6:.0f}M / {total / 1e6:.0f}M tokens")
    assert not want and off == total, f"{len(want)} segments missing from the shards"
    tok.flush()
    del tok
    np.save(store / "bars.npy", np.concatenate(bars_all) if bars_all else np.zeros(0, np.int32))
    index = store / "index.pkl"
    pending = index.with_suffix(".tmp")
    with pending.open("wb") as fh:                             # published last = "complete"
        pickle.dump({k: np.asarray(v) for k, v in idx.items()}, fh)
    pending.replace(index)
    return store


def load_token_store(store_dir) -> dict:
    """{'finetune': [...], 'pretrain': [...], 'pretrain_val': [...]} of Pieces whose ids
    are read-only views into the memory-mapped token file (pages load on demand and
    are shared with data-loader workers)."""
    store = Path(store_dir)
    with open(store / "index.pkl", "rb") as fh:
        idx = pickle.load(fh)
    tok = np.load(store / "tokens.npy", mmap_mode="r")
    bars = np.load(store / "bars.npy", mmap_mode="r")
    out = {g: [] for g in STORE_GROUPS}
    for k in range(len(idx["offset"])):
        o, n = int(idx["offset"][k]), int(idx["length"][k])
        bo, bn = int(idx["bar_offset"][k]), int(idx["bar_length"][k])
        g = str(idx["group"][k])
        out[g].append(D.Piece(tok[o:o + n], bars[bo:bo + bn], str(idx["composer"][k]),
                              int(idx["style"][k]), "train" if g == "finetune" else g,
                              str(idx["title"][k]), uid=UID_OFFSET + k))
    return out


def ensure_token_store(cache_dir, drive_store, local_store, named, **caps) -> Path:
    """Builds the store once (into local disk, then copied to Drive); later sessions copy
    it from Drive to local disk, where memory-mapped reads are fast."""
    import shutil
    drive_store, local_store = Path(drive_store), Path(local_store)
    if token_store_ready(local_store):
        return local_store
    if token_store_ready(drive_store):
        print("copying token store from Drive to local disk ...")
        shutil.copytree(drive_store, local_store, dirs_exist_ok=True)
        return local_store
    build_token_store(cache_dir, local_store, named, **caps)
    print("saving token store to Drive ...")
    shutil.copytree(local_store, drive_store, dirs_exist_ok=True)
    return local_store

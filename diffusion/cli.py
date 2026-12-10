"""MusicDiT-Small command line. Run from the repository root with the diffusion environment:

    diffusion/.venv/bin/python -m diffusion.cli <command> [options]

Commands (see diffusion/README.md):
  env         environment, device and asset report
  fetch       download MAESTRO MIDI, VAE checkpoint, SoundFont, upstream file list (SHA256-verified)
  preprocess  MAESTRO audit: 4-class composer map, per-split counts, window manifests
  vae-check   phase-1 gates: VAE checkpoint keys, reconstruction, orientation control, MIDI round trip
  cache       build the scaled latent cache (resumable)
  overfit     fixed-noise tiny-batch overfit check on real cached latents
  benchmark   MPS training benchmark (warm-up + measured steps)
  train       train MusicDiT-Small (resumable, EMA, periodic checkpoints)
  sample      generate latents -> MIDI/WAV for one composer and seed(s)
  export      samples for every composer + samples.jsonl manifest
  render      render an existing MIDI file to WAV
  test        run the diffusion/ test suite (pytest)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def _cfg(args):
    from .common import load_config

    return load_config(args.config)


def cmd_env(args) -> int:
    import platform

    import mido
    import numpy
    import timm
    import torch

    from . import upstream
    from .common import cfg_path, sha256_file

    cfg = _cfg(args)
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "mps_available": torch.backends.mps.is_available(),
        "timm": timm.__version__,
        "numpy": numpy.__version__,
        "mido": mido.__version__,
        "pretty_midi": str(Path(upstream.pretty_midi.__file__).relative_to(upstream.VENDOR_DIR.parent.parent)),
        "upstream_sha": upstream.UPSTREAM_SHA,
    }
    try:
        from .render import fluidsynth_version

        info["fluidsynth"] = fluidsynth_version()
    except FileNotFoundError as e:
        info["fluidsynth"] = f"missing ({e})"
    assets = {}
    for key, spec in cfg["assets"].items():
        path = cfg_path(cfg, key)
        if not path.exists():
            assets[key] = "missing"
            continue
        digest = sha256_file(path) if args.verify else None
        assets[key] = {
            "path": str(path.relative_to(cfg_path(cfg, "outputs_dir").parent)),
            "sha256_ok": (digest == spec["sha256"]) if digest else "not checked (use --verify)",
        }
    info["assets"] = assets
    print(json.dumps(info, indent=2))
    return 0


def cmd_fetch(args) -> int:
    import urllib.request

    from .common import cfg_path, sha256_file

    cfg = _cfg(args)
    keys = args.only.split(",") if args.only else list(cfg["assets"])
    for key in keys:
        spec = cfg["assets"][key]
        path = cfg_path(cfg, key)
        if path.exists() and sha256_file(path) == spec["sha256"]:
            print(f"[ok] {key}: {path.name} present, SHA256 verified")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        print(f"[get] {key}: {spec['url']}")
        with urllib.request.urlopen(spec["url"]) as r, open(tmp, "wb") as f:
            while block := r.read(1 << 22):
                f.write(block)
        digest = sha256_file(tmp)
        if spec.get("sha256") and digest != spec["sha256"]:
            tmp.unlink()
            print(f"[FAIL] {key}: SHA256 {digest} != expected {spec['sha256']}")
            return 1
        tmp.replace(path)
        print(f"[ok] {key}: downloaded, SHA256 {digest}")
    return 0


def cmd_preprocess(args) -> int:
    from .preprocess import run_audit

    report = run_audit(_cfg(args), limit=args.limit)
    print(json.dumps({"classes": report["composer_classes"], "per_split": report["per_split"]}, indent=2))
    return 0


def cmd_vae_check(args) -> int:
    from .checks import run_phase1_checks

    r = run_phase1_checks(_cfg(args))
    v, o = r["vae_reconstruction"], r["orientation_control"]
    summary = {
        "vae_missing_keys": r["vae_checkpoint"]["missing_keys"],
        "vae_unexpected_key_prefixes": r["vae_checkpoint"]["unexpected_key_prefixes"],
        "roundtrip_note_f1": [p["notes_frame_exact"]["f1"] for p in r["midi_roundtrip"]["performances"]],
        "vae_note_f1_tol0": [w["notes_tol0"]["f1"] for w in v["windows"]],
        "encode_clip_vs_upstream": v["encode_clip_vs_upstream_get_kl_input_max_abs_diff"],
        "orientation_passed": o["passed"],
        "orientation_mse_ratio": o["mse_ratio_swapped_over_correct"],
    }
    print(json.dumps(summary, indent=2))
    return 0 if o["passed"] and not r["vae_checkpoint"]["missing_keys"] else 1


def cmd_cache(args) -> int:
    from .dataset import build_cache

    manifest = build_cache(_cfg(args), splits=args.splits.split(",") if args.splits else None,
                           limit_perfs=args.limit_perfs)
    print(json.dumps({k: manifest[k] for k in ("scale", "counts", "cache_id")}, indent=2))
    return 0


def cmd_overfit(args) -> int:
    from .train import overfit_check

    r = overfit_check(_cfg(args), steps=args.steps, batch_size=args.batch_size, device_name=args.device)
    print(json.dumps({k: v for k, v in r.items() if k != "losses"}, indent=2))
    return 0 if r["passed"] else 1


def cmd_benchmark(args) -> int:
    from .train import benchmark

    r = benchmark(_cfg(args), warmup=args.warmup, steps=args.steps, batch_size=args.batch_size,
                  device_name=args.device)
    print(json.dumps(r, indent=2))
    return 0


def cmd_train(args) -> int:
    from .train import train

    train(_cfg(args), resume=args.resume, max_steps=args.max_steps, run_name=args.run_name)
    return 0


def cmd_sample(args) -> int:
    from .sample import generate

    seeds = [int(s) for s in str(args.seed).split(",")]
    rows = generate(_cfg(args), composer=args.composer, seeds=seeds, sampler=args.sampler,
                    checkpoint=args.checkpoint, out_dir=args.out, wav=not args.no_wav, device_name=args.device)
    for r in rows:
        print(json.dumps(r))
    return 0


def cmd_export(args) -> int:
    from .sample import export_all

    path = export_all(_cfg(args), seeds_per_composer=args.seeds_per_composer, sampler=args.sampler,
                      checkpoint=args.checkpoint, out_dir=args.out, device_name=args.device)
    print(f"wrote {path}")
    return 0


def cmd_render(args) -> int:
    from .common import cfg_path
    from .render import midi_to_wav

    cfg = _cfg(args)
    r = cfg["render"]
    out = args.out or str(Path(args.midi).with_suffix(".wav"))
    info = midi_to_wav(args.midi, out, cfg_path(cfg, "soundfont"), r["sample_rate"], r["gain"])
    print(json.dumps(info, indent=2))
    return 0


def cmd_test(args, extra: list[str]) -> int:
    tests = Path(__file__).resolve().parent / "tests"
    return subprocess.call([sys.executable, "-m", "pytest", str(tests), *extra])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m diffusion.cli", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="config YAML (default: diffusion/config.yaml)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("env"); s.add_argument("--verify", action="store_true", help="hash assets"); s.set_defaults(fn=cmd_env)
    s = sub.add_parser("fetch"); s.add_argument("--only", help="comma list of asset keys"); s.set_defaults(fn=cmd_fetch)
    s = sub.add_parser("preprocess"); s.add_argument("--limit", type=int, help="performances per split (debug)"); s.set_defaults(fn=cmd_preprocess)
    s = sub.add_parser("vae-check"); s.set_defaults(fn=cmd_vae_check)
    s = sub.add_parser("cache")
    s.add_argument("--splits", help="comma list (default: train,validation,test)")
    s.add_argument("--limit-perfs", type=int, help="performances per split (debug; writes a separate cache)")
    s.set_defaults(fn=cmd_cache)
    s = sub.add_parser("overfit")
    s.add_argument("--steps", type=int, default=300); s.add_argument("--batch-size", type=int, default=8)
    s.add_argument("--device", default="mps"); s.set_defaults(fn=cmd_overfit)
    s = sub.add_parser("benchmark")
    s.add_argument("--warmup", type=int, default=20); s.add_argument("--steps", type=int, default=200)
    s.add_argument("--batch-size", type=int, default=None); s.add_argument("--device", default="mps")
    s.set_defaults(fn=cmd_benchmark)
    s = sub.add_parser("train")
    s.add_argument("--resume", default=None, help="'latest' or a checkpoint path")
    s.add_argument("--max-steps", type=int, default=None); s.add_argument("--run-name", default=None)
    s.set_defaults(fn=cmd_train)
    s = sub.add_parser("sample")
    s.add_argument("--composer", type=int, required=True); s.add_argument("--seed", default="42", help="int or comma list")
    s.add_argument("--sampler", default=None, choices=["ddim50", "ddpm1000"])
    s.add_argument("--checkpoint", default=None, help="best | latest | path"); s.add_argument("--out", default=None)
    s.add_argument("--no-wav", action="store_true"); s.add_argument("--device", default=None)
    s.set_defaults(fn=cmd_sample)
    s = sub.add_parser("export")
    s.add_argument("--seeds-per-composer", type=int, default=None)
    s.add_argument("--sampler", default=None, choices=["ddim50", "ddpm1000"])
    s.add_argument("--checkpoint", default=None); s.add_argument("--out", default=None); s.add_argument("--device", default=None)
    s.set_defaults(fn=cmd_export)
    s = sub.add_parser("render"); s.add_argument("midi"); s.add_argument("--out", default=None); s.set_defaults(fn=cmd_render)
    s = sub.add_parser("test", help="extra args are passed to pytest"); s.set_defaults(fn=cmd_test)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    if args.cmd == "test":
        return cmd_test(args, extra)
    if extra:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())

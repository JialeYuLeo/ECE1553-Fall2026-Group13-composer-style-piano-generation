"""Phase-1 acceptance gates on real data: MIDI round trip, VAE reconstruction, orientation control.

Run with ``python -m diffusion.cli vae-check``. Writes ``outputs/phase1/report.json``
and MIDI/WAV listening files under ``outputs/phase1/listen/``.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import render, upstream
from .common import cfg_path, get_device, write_json
from .preprocess import load_manifests, maestro_path, midi_to_roll, normalize, to_uint8
from .vae import decode_clip, encode_clip, load_vae

FS = 100


# --------------------------------------------------------------------------- metrics
def frame(t: float, fs: int = FS) -> int:
    """Frame index as the representation quantizes time (``int(t * fs)``, i.e. floor)."""
    return int(np.floor(t * fs + 1e-6))


def match_notes(ref, est, tol_frames: int = 0, fs: int = FS) -> dict[str, Any]:
    """Greedy one-to-one matching on (pitch, onset frame within tol). Notes: (pitch, start, end, vel).

    Times are quantized like the roll (floor to 10 ms frames), so tol 0 means frame-exact.
    """
    by_pitch = defaultdict(list)
    for j, n in enumerate(est):
        by_pitch[n[0]].append(j)
    used = set()
    pairs = []
    for i, (p, s, e, v) in enumerate(ref):
        fr = frame(s, fs)
        best, best_d = None, None
        for j in by_pitch.get(p, []):
            if j in used:
                continue
            d = abs(frame(est[j][1], fs) - fr)
            if d <= tol_frames and (best_d is None or d < best_d):
                best, best_d = j, d
        if best is not None:
            used.add(best)
            pairs.append((i, best))
    m = len(pairs)
    prec = m / len(est) if est else float(len(ref) == 0)
    rec = m / len(ref) if ref else float(len(est) == 0)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    off_err = [abs(frame(ref[i][2], fs) - frame(est[j][2], fs)) for i, j in pairs]
    vel_err = [abs(ref[i][3] - est[j][3]) for i, j in pairs]
    return {
        "ref_notes": len(ref), "est_notes": len(est), "matched": m,
        "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
        "offset_exact_frac": round(float(np.mean([e == 0 for e in off_err])), 4) if pairs else None,
        "offset_mae_frames": round(float(np.mean(off_err)), 3) if pairs else None,
        "velocity_exact_frac": round(float(np.mean([e == 0 for e in vel_err])), 4) if pairs else None,
        "velocity_mae": round(float(np.mean(vel_err)), 3) if pairs else None,
    }


def pedal_down_series(events: list[tuple[float, int]], n_frames: int, fs: int = FS, initial: bool = False) -> np.ndarray:
    """Sample-and-hold sustain state (value >= 64) per frame."""
    out = np.zeros(n_frames, dtype=bool)
    state, last = initial, 0
    for t, v in sorted(events):
        f = min(max(int(round(t * fs)), 0), n_frames)
        out[last:f] = state
        state, last = v >= 64, f
    out[last:] = state
    return out


def pedal_agreement(ref_events, est_events, n_frames: int, ref_initial: bool = False) -> dict[str, Any]:
    a = pedal_down_series(ref_events, n_frames, initial=ref_initial)
    b = pedal_down_series(est_events, n_frames)
    return {"frames": n_frames, "agreement": round(float((a == b).mean()), 4),
            "ref_down_frac": round(float(a.mean()), 4), "est_down_frac": round(float(b.mean()), 4)}


def roll_midi(x_norm: torch.Tensor) -> list:
    """Continuous normalized rolls [B,3,128,T] -> list of PrettyMIDI via the upstream path."""
    return [render.roll_to_midi(r) for r in render.postprocess(x_norm)]


# --------------------------------------------------------------------------- selection
def select_test_windows(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """One test performance per class (lowest perf_id), most onset-dense window with pedal events."""
    perfs, windows, cmap = load_manifests(cfg)
    names = {c["id"]: c["name"] for c in cmap["classes"]}
    picks = []
    for cid in sorted(names):
        p = perfs[(perfs.split == "test") & (perfs.composer_id == cid)].sort_values("perf_id").iloc[0]
        roll = midi_to_roll(maestro_path(cfg, p.midi_filename), FS)
        w = windows[(windows.perf_id == p.perf_id) & (~windows.background)]
        scores = [
            (int((roll[1, :, s : s + 1024] > 0).sum()), int((roll[2, 21, s : s + 1024] > 0).sum()), s)
            for s in w.start_frame
        ]
        with_pedal = [t for t in scores if t[1] > 0] or scores
        onsets, pedals, start = max(with_pedal)
        picks.append({
            "tag": f"c{cid}_{names[cid].split()[-1].lower()}",
            "class_id": cid, "class_name": names[cid], "midi_filename": p.midi_filename,
            "title": p.canonical_title, "composer": p.canonical_composer, "start_frame": int(start),
            "onsets_in_window": onsets, "pedal_events_in_window": pedals, "roll": roll,
        })
    return picks


# --------------------------------------------------------------------------- gates
def midi_roundtrip_gate(picks: list[dict[str, Any]], listen_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Whole performance MIDI -> roll -> MIDI (upstream path), plus one boundary-crossing window."""
    out: dict[str, Any] = {"performances": []}
    for pk in picks:
        midi = upstream.pretty_midi.PrettyMIDI(str(maestro_path(cfg, pk["midi_filename"])))
        ref = render.notes_of(midi)
        roll = pk["roll"]
        x = torch.from_numpy(normalize(to_uint8(roll)))[None]
        pm = roll_midi(x)[0]
        est = render.notes_of(pm)
        n_frames = roll.shape[-1]
        # categories that the representation cannot preserve exactly
        subframe = sum(1 for n in ref if int(n[1] * FS) == int(n[2] * FS))
        low_vel = sum(1 for n in ref if n[3] <= 3)
        restrike = 0
        last_end: dict[int, float] = {}
        for p_, s, e, v in sorted(ref, key=lambda n: (n[0], n[1])):
            if p_ in last_end and int(s * FS) <= int(last_end[p_] * FS):
                restrike += 1
            last_end[p_] = max(e, last_end.get(p_, -1.0))
        ref_ped = [(t, v) for t, v in render.pedal_events(midi)]
        est_ped = render.pedal_events(pm)
        out["performances"].append({
            "midi_filename": pk["midi_filename"],
            "notes_frame_exact": match_notes(ref, est, tol_frames=0),
            "ref_notes_subframe_duration": subframe,
            "ref_notes_velocity_le_3": low_vel,
            "ref_notes_touching_or_overlapping_same_pitch": restrike,
            "pedal": {"ref_cc64_events": len(ref_ped), "est_cc64_events": len(est_ped),
                      **pedal_agreement(ref_ped, est_ped, n_frames)},
            "midi_valid": True,
        })
    # boundary window: notes crossing both edges and pedal held across the start
    pk = picks[0]
    roll = pk["roll"]
    midi = upstream.pretty_midi.PrettyMIDI(str(maestro_path(cfg, pk["midi_filename"])))
    ref_all = render.notes_of(midi)
    ped_all = render.pedal_events(midi)
    best = None
    for s in range(0, roll.shape[-1] - 1024, 128):
        t0, t1 = s / FS, (s + 1024) / FS
        cross_start = [n for n in ref_all if n[1] < t0 < n[2] and int(n[2] * FS) > s]
        cross_end = [n for n in ref_all if n[1] < t1 < n[2] and int(n[1] * FS) < s + 1024]
        down = pedal_down_series([(t, v) for t, v in ped_all if t <= t0 + 1e-9], s + 1)[-1]
        score = (len(cross_start) > 0) + (len(cross_end) > 0) + bool(down)
        if best is None or score > best[0]:
            best = (score, s, cross_start, cross_end, bool(down))
        if score == 3:
            break
    _, s, cross_start, cross_end, down_at_start = best
    win = roll[:, :, s : s + 1024]
    pm = roll_midi(torch.from_numpy(normalize(to_uint8(win)))[None])[0]
    est = render.notes_of(pm)
    t0 = s / FS
    starts_at_zero = {p for p, st, e, v in est if st == 0.0}
    ends_at_clip = {p for p, st, e, v in est if abs(e - 10.24) < 1e-6}
    ped_ref = [(t - t0, v) for t, v in ped_all if t0 <= t < t0 + 10.24]
    out["boundary_window"] = {
        "midi_filename": pk["midi_filename"], "start_frame": s,
        "notes_crossing_start": len(cross_start),
        "crossing_start_rendered_from_0s": sum(1 for n in cross_start if n[0] in starts_at_zero),
        "notes_crossing_end": len(cross_end),
        "crossing_end_closed_at_10_24s": sum(1 for n in cross_end if n[0] in ends_at_clip),
        "pedal_down_at_window_start_in_source": down_at_start,
        "pedal_state_at_start_representable": False,
        "pedal_release_appended_at_end": any(abs(t - 10.24) < 1e-6 and v == 0 for t, v in render.pedal_events(pm)),
        "pedal_agreement_vs_source_with_held_start": pedal_agreement(ped_ref, render.pedal_events(pm), 1024, ref_initial=down_at_start),
    }
    render.write_midi(pm, listen_dir / f"boundary_{pk['tag']}_roll_roundtrip.mid")
    return out


@torch.no_grad()
def vae_gates(picks, vae, device, listen_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    mb = cfg["vae"]["encode_microbatch"]
    x = torch.stack([torch.from_numpy(normalize(to_uint8(p["roll"][:, :, p["start_frame"] : p["start_frame"] + 1024]))) for p in picks]).to(device)
    B = x.shape[0]
    u = encode_clip(x, vae, mb)
    u2 = encode_clip(x, vae, mb)
    u_single = torch.cat([encode_clip(x[i : i + 1], vae, mb) for i in range(B)])
    u_up = upstream.get_kl_input(device)(x, microbatch=-1, model=vae, scale_factor=1.0, recombine=False)
    xr = decode_clip(u, vae, saved_scale=1.0, microbatch=mb)
    xr_single = torch.cat([decode_clip(u[i : i + 1], vae, 1.0, mb) for i in range(B)])
    dec_up = upstream.midi_util_functions()["decode_sample_for_midi"](
        u.clone(), embed_model=vae, scale_factor=1.0, threshold=-0.95
    ).cpu().numpy().transpose(0, 3, 1, 2)
    ours_u8 = render.postprocess(xr)

    err = (xr - x).float()
    per_ch = [round(float((err[:, c] ** 2).mean()), 5) for c in range(3)]
    col_err = err.abs().mean(dim=(0, 1, 2)).cpu().numpy()  # per time column
    seam_cols = sorted({k * 128 + d for k in range(1, 8) for d in (-1, 0)})
    interior = np.setdiff1d(np.arange(1024), sorted({k * 128 + d for k in range(0, 9) for d in (-2, -1, 0, 1)}))
    result: dict[str, Any] = {
        "latent_shape": list(u.shape), "latent_dtype": str(u.dtype), "latent_finite": bool(torch.isfinite(u).all()),
        "latent_mean": round(float(u.mean()), 5), "latent_std": round(float(u.std()), 5),
        "recon_shape": list(xr.shape),
        "repeat_encode_max_abs_diff": float((u - u2).abs().max()),
        "batched_vs_single_encode_max_abs_diff": float((u - u_single).abs().max()),
        "batched_vs_single_decode_max_abs_diff": float((xr - xr_single).abs().max()),
        "encode_clip_vs_upstream_get_kl_input_max_abs_diff": float((u - u_up).abs().max()),
        "postprocess_vs_upstream_decode_sample_for_midi_mismatched_values": int((ours_u8 != dec_up).sum()),
        "recon_mse_per_channel": dict(zip(["ch0_velocity", "ch1_onset", "ch2_pedal"], per_ch)),
        "recon_mse_total": round(float((err ** 2).mean()), 5),
        "seam_mean_abs_err": round(float(col_err[seam_cols].mean()), 5),
        "interior_mean_abs_err": round(float(col_err[interior].mean()), 5),
        "windows": [],
    }
    orig_pms, vae_pms = roll_midi(x.cpu()), roll_midi(xr.cpu())
    soundfont = cfg_path(cfg, "soundfont")
    rcfg = cfg["render"]
    for i, pk in enumerate(picks):
        ref, est = render.notes_of(orig_pms[i]), render.notes_of(vae_pms[i])
        a = render.write_midi(orig_pms[i], listen_dir / f"{pk['tag']}_A_roll_roundtrip.mid")
        b = render.write_midi(vae_pms[i], listen_dir / f"{pk['tag']}_B_vae_reconstruction.mid")
        wa = render.midi_to_wav(a, a.with_suffix(".wav"), soundfont, rcfg["sample_rate"], rcfg["gain"], 10.24)
        wb = render.midi_to_wav(b, b.with_suffix(".wav"), soundfont, rcfg["sample_rate"], rcfg["gain"], 10.24)
        # seam-local note behaviour: onsets within +-2 frames of a 1.28 s boundary
        seam_ref = [n for n in ref if min(abs(round(n[1] * FS) - k * 128) for k in range(1, 8)) <= 2]
        result["windows"].append({
            "tag": pk["tag"], "composer": pk["composer"], "title": pk["title"],
            "midi_filename": pk["midi_filename"], "start_frame": pk["start_frame"],
            "notes_tol0": match_notes(ref, est, 0), "notes_tol2": match_notes(ref, est, 2),
            "notes_near_seams_tol2": match_notes(seam_ref, [n for n in est if min(abs(round(n[1] * FS) - k * 128) for k in range(1, 8)) <= 4], 2),
            "pedal": {"orig_cc64_events": len(render.pedal_events(orig_pms[i])), "vae_cc64_events": len(render.pedal_events(vae_pms[i])),
                      **pedal_agreement(render.pedal_events(orig_pms[i]), render.pedal_events(vae_pms[i]), 1024)},
            "wav_orig": {k: wa[k] for k in ("wav_seconds", "rms", "non_silent")},
            "wav_vae": {k: wb[k] for k in ("wav_seconds", "rms", "non_silent")},
        })
    result["render_settings"] = {k: v for k, v in wa.items() if k not in ("wav_seconds", "rms", "peak", "non_silent", "channels")}
    return result


@torch.no_grad()
def orientation_control(picks, vae, device, listen_dir: Path) -> dict[str, Any]:
    """Correct vs pitch/time-swapped encode->decode of one active, non-symmetric segment."""
    best = None
    for pk in picks:
        w = pk["roll"][:, :, pk["start_frame"] : pk["start_frame"] + 1024]
        for k in range(8):
            seg = w[:, :, k * 128 : (k + 1) * 128]
            score = int((seg[1] > 0).sum())
            if best is None or score > best[0]:
                best = (score, pk, k, seg)
    _, pk, k, seg_raw = best
    seg = torch.from_numpy(normalize(to_uint8(seg_raw)))[None].to(device)  # (1,3,128,128)
    asym = float((seg - seg.transpose(-1, -2)).abs().max())
    correct = vae.decode(vae.encode(seg, range_fix=False).mode())
    swapped = vae.decode(vae.encode(seg.transpose(-1, -2).contiguous(), range_fix=False).mode()).transpose(-1, -2)
    out = {"source": pk["midi_filename"], "start_frame": pk["start_frame"] + k * 128, "onsets_in_segment": best[0],
           "max_abs_asymmetry": asym}
    ref = render.notes_of(roll_midi(seg.cpu())[0])
    for name, r in (("correct", correct), ("swapped", swapped)):
        e = (r - seg).float()
        pm = roll_midi(r.cpu())[0]
        out[name] = {
            "mse_total": round(float((e ** 2).mean()), 5),
            "mse_per_channel": [round(float((e[:, c] ** 2).mean()), 5) for c in range(3)],
            "notes_tol2": match_notes(ref, render.notes_of(pm), 2),
            "pedal_agreement": pedal_agreement(render.pedal_events(roll_midi(seg.cpu())[0]), render.pedal_events(pm), 128)["agreement"],
        }
        render.write_midi(pm, listen_dir / f"orientation_{name}.mid")
    render.write_midi(roll_midi(seg.cpu())[0], listen_dir / "orientation_source.mid")
    ratio = out["swapped"]["mse_total"] / max(out["correct"]["mse_total"], 1e-12)
    f1_gap = out["correct"]["notes_tol2"]["f1"] - out["swapped"]["notes_tol2"]["f1"]
    out["mse_ratio_swapped_over_correct"] = round(ratio, 3)
    out["note_f1_gap"] = round(f1_gap, 4)
    out["criterion"] = "PASS if swapped MSE >= 2x correct AND note F1 (tol 2 frames) drops by >= 0.2"
    out["passed"] = bool(ratio >= 2.0 and f1_gap >= 0.2)
    return out


def run_phase1_checks(cfg: dict[str, Any]) -> dict[str, Any]:
    device = get_device(cfg["vae"]["device"])
    out_dir = cfg_path(cfg, "outputs_dir") / "phase1"
    listen_dir = out_dir / "listen"
    listen_dir.mkdir(parents=True, exist_ok=True)
    picks = select_test_windows(cfg)
    vae, vae_report = load_vae(cfg, device)
    report = {
        "vae_checkpoint": vae_report,
        "selected_windows": [{k: v for k, v in p.items() if k != "roll"} for p in picks],
        "midi_roundtrip": midi_roundtrip_gate(picks, listen_dir, cfg),
        "vae_reconstruction": vae_gates(picks, vae, device, listen_dir, cfg),
        "orientation_control": orientation_control(picks, vae, device, listen_dir),
    }
    write_json(out_dir / "report.json", report)
    return report

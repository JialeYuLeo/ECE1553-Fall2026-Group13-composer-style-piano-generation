"""Validation metrics for the codec and both priors."""

import math

import numpy as np
import torch

from vae.evaluation.reconstruction import code_usage, score
from vae.models import codec
from vae.models.pedal import LIGHT, PRESS, RELEASE, decode_pedal, pedal_losses
from vae.models.priors import objective
from vae.runtime import DEVICE, amp


def f1(predicted, target):
    hits = np.count_nonzero(predicted & target)
    return float(2 * hits / max(1, predicted.sum() + target.sum()))


def pedal_stats(state, actions, target, weights, action_scale=1.0):
    """Compare the decoded path to CC64 at the same grid positions."""
    down = torch.as_tensor(target, device=state.device)
    bce, ce = pedal_losses(state, actions, down, weights)
    predicted = decode_pedal(state, actions * action_scale)
    actual = np.diff(target.astype(np.int8), axis=1) + 1
    decoded = np.diff(predicted.astype(np.int8), axis=1) + 1
    return dict(
        pedal_bce=float(bce.mean()),
        pedal_action_ce=float(ce.mean()),
        pedal_f1=f1(predicted, target),
        pedal_down=float(predicted.mean()),
        pedal_target=float(target.mean()),
        press_f1=f1(decoded == PRESS, actual == PRESS),
        release_f1=f1(decoded == RELEASE, actual == RELEASE),
        change_f1=f1(np.diff(predicted, axis=1), np.diff(target, axis=1)),
        state_only_release_f1=f1(
            np.diff((state.cpu().numpy() >= 0).astype(np.int8), axis=1) == -1, actual == RELEASE
        ),
    )


@torch.inference_mode()
def prior_stats(stage, model, validation, ids, cfg):
    model.eval()
    totals = torch.zeros(5, dtype=torch.float64, device=DEVICE)
    for j in range(0, len(ids), cfg["batch"]):
        batch = validation.batch(ids[j : j + cfg["batch"]])
        with amp(cfg):
            logits, target = model(*batch)
            loss = objective(logits, target)
        valid = target >= 0
        pred = logits.argmax(-1)
        hit = pred.eq(target)
        if stage == "melody":
            active = valid & target.ne(0)
        else:
            empty = model.empty[2:]
            active = target.view(-1, 3).ne(empty).any(-1).repeat_interleave(3)
        totals += torch.stack([loss, hit.sum(), valid.sum(), (hit & active).sum(), active.sum()])
    ce, hit, n, correct, active = totals.tolist()
    if not math.isfinite(ce) or n == 0:
        raise ValueError("Invalid validation loss or target count")
    stats = dict(
        val_ce=ce / n,
        accuracy=hit / n,
        active_accuracy=correct / max(1, active),
        targets=int(n),
        active_targets=int(active),
    )
    return stats


@torch.inference_mode()
def predict_pedal(model, data, ids, cfg):
    model.eval()
    states, actions = [], []
    for start in range(0, len(ids), cfg["batch"]):
        batch = data.batch(ids[start : start + cfg["batch"]])
        with amp(cfg):
            state, action = model(*batch)
        states.append(state.float())
        actions.append(action.float())
    return torch.cat(states), torch.cat(actions)


def metric(stage, model, validation, cfg):
    if stage == "pedal":
        ids = validation.fixed(cfg)
        state, actions = predict_pedal(model, validation, ids, cfg)
        r = pedal_stats(state, actions, validation.pedal[ids], model.action_weights, LIGHT)
        loss = (
            cfg["pedal_weight"] * r["pedal_bce"] + cfg["pedal_action_weight"] * r["pedal_action_ce"]
        )
        print(
            f"Validation loss {loss:.5f}  state BCE {r['pedal_bce']:.4f}  action CE {r['pedal_action_ce']:.4f}  "
            f"change F1 {r['change_f1']:.2%}  release F1 {r['release_f1']:.2%}"
        )
        return loss, r
    if stage == "codec":
        r = codec_stats(model, validation, cfg)
        print(
            f"Validation CE {r['ce']:.5f}  onset F1 {r['onset_f1']:.2%}  exact {r['note_f1']:.2%}  top {r['top_f1']:.2%}"
        )
        return r["ce"], r
    r = prior_stats(stage, model, validation, validation.fixed(cfg), cfg)
    print(
        f"Validation CE {r['val_ce']:.5f}  accuracy {r['accuracy']:.2%}  active {r['active_accuracy']:.2%}"
    )
    return r["val_ce"], r


def symbols(lengths):
    # One count per role and time cell. Each actual note supplies key and duration.
    return int(2 * (len(lengths) * codec.STEPS + np.sum(lengths)))


@torch.inference_mode()
def codec_stats(model, validation, cfg):
    model.eval()
    ids = validation.fixed(cfg["validation_clips"], cfg["seed"])
    clips = validation.clips(ids)
    predictions = []
    all_codes = [[], []]
    loss = 0.0
    for i in range(0, len(ids), cfg["batch"]):
        sl = slice(i, i + cfg["batch"])
        x, y = codec.pack(clips[sl], validation.labels[ids[sl]], cfg)
        with amp(cfg):
            ce, _, codes = model(x, y)
            predictions.append(model.decode(codes, y).cpu())
        loss += float(ce)
        for dst, z in zip(all_codes, codes):
            dst.append(z.cpu().numpy())
    v = loss / symbols(validation.lengths[ids])
    if not math.isfinite(v):
        raise ValueError("Nonfinite validation CE")
    pred = codec.unroll(torch.cat(predictions))
    real = codec.unroll(codec.pack(clips, validation.labels[ids], cfg, torch.device("cpu"))[0])
    roles = {r: score(real[r], pred[r]) for r in codec.ROLES}
    return dict(
        ce=v,
        **score(clips, codec.combine(pred)),
        roles=roles,
        usage=code_usage(tuple(np.concatenate(s) for s in all_codes), cfg),
    )

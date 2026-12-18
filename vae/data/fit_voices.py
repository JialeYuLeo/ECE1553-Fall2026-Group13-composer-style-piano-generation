"""Fit upper-line and note-link trees from train-only MAESTRO mixtures."""

import numpy as np

from vae.data import voices as voice
from vae.runtime import atomic_npz


def mixture(pool, rng):
    # A top line and bass, with optional interior strands and chord filling.
    n = rng.choice([2, 3, 4], p=[0.46, 0.40, 0.14])
    center = rng.normal(60, 4)
    width = rng.uniform(13, 32)
    parts = []
    for r in range(n):
        a = pool[rng.integers(len(pool))].copy()
        pitch = center + width * (0.5 - r / (n - 1))
        a[:, 1] += round(pitch - np.median(a[:, 1]))
        a[:, 0] += rng.integers(-3, 4)
        a = a[(a[:, 0] >= 0) & (a[:, 0] < 32)]
        if rng.random() < 0.35:
            a = a[::2]
            a[:-1, 2] = np.diff(a[:, 0])
        for t, p, d in a:
            d = int(d) + int(rng.choice([0, 0, 0, 0, 1, 1, 2, 3]))
            parts.append((t, p, min(32 - t, d), r))
            if rng.random() < 0.19:
                parts.append(
                    (
                        t,
                        p + int(rng.choice([3, 4, 5, 7])) * (-1 if r == 0 else 1),
                        min(32 - t, d),
                        -1,
                    )
                )
    seen = {}
    for t, p, d, r in parts:
        if (t, p) not in seen or seen[t, p][1] == -1:
            seen[t, p] = (d, r)
    x = np.array(sorted((t, p, d, r) for (t, p), (d, r) in seen.items()))
    role = x[:, 3]
    return x[:, :3], np.where(role == 0, 1, np.where(role == n - 1, 2, 0)), role


def feats(x):
    t, p, d = x.T
    dt = t[None, :] - t[:, None]
    dp = p[None, :] - p[:, None]
    sust = (dt < 0) & (dt + d[None, :] > 0)
    a = [p, d, np.minimum(4, d), t % 4 == 0, t % 2 == 0]
    for mask in [dt == 0, sust, abs(dt) <= 4, abs(dt) <= 12]:
        for q in [dp, -dp]:
            a += [
                (mask & (q > 0)).sum(1),
                np.where(mask, q, 0).max(1),
                np.where(mask & (q > 0), q, 36).min(1),
            ]
        a += [mask.sum(1), np.where(mask, dp, 0).sum(1) / np.maximum(1, mask.sum(1))]
    for side in [dt, -dt]:
        for gap in [2, 6]:
            a += [np.where((side > 0) & (side <= gap), abs(dp), 36).min(1)]
    for side in [dp, -dp]:
        a += [((dt > 0) & (dt < d[:, None]) & (side > 0)).sum(1)]
    role = np.column_stack(a)
    i, j = np.where((dt > 0) & (dt <= 12))
    steps = t[j] - t[i]
    gap = steps - d[i]
    jump = abs(p[j] - p[i])
    mid = (dt[i] > 0) & (dt[i] < steps[:, None])
    links = np.column_stack(
        [
            steps,
            gap,
            abs(gap),
            jump,
            d[i],
            d[j],
            abs(d[j] - d[i]),
            p[j] - p[i],
            np.where(mid, abs(dp[i]), 36).min(1),
            np.where(mid, abs(dp[j]), 36).min(1),
            np.where(dt[i] == steps[:, None], abs(dp[i]), 36).min(1),
            np.where(dt[j] == -steps[:, None], abs(dp[j]), 36).min(1),
            (mid & (abs(dp[i]) <= 4)).sum(1),
            (mid & (abs(dp[j]) <= 4)).sum(1),
        ]
    )
    return role, links, i, j


def samples(pool, n, rng):
    X = []
    Y = []
    L = []
    Z = []
    for _ in range(n):
        x, r, s = mixture(pool, rng)
        a, b, i, j = feats(x)
        nextid = np.full(len(x), -1)
        for k in np.unique(s[s >= 0]):
            loc = np.flatnonzero(s == k)
            nextid[loc[:-1]] = loc[1:]
        ok = nextid[i] == j
        use = ok | (rng.random(len(i)) < 0.28)
        X.append(a)
        Y.append(r)
        L.append(b[use])
        Z.append(ok[use])
    return [np.concatenate(v) for v in (X, Y, L, Z)]


def lines(train, seed):
    """Collect monophonic excerpts from MAESTRO train only."""
    rng = np.random.default_rng(seed)
    candidates = np.flatnonzero((train.lengths >= 5) & (train.lengths <= 28))
    pool = []
    for j in rng.permutation(candidates)[:225000]:
        i = train.ids[j]
        a = train.x[train.ptr[i] : train.ptr[i + 1]].astype(int)
        t, p, d = a.T
        gaps = np.diff(t)
        jumps = abs(np.diff(p))
        if t[-1] - t[0] < 16 or (gaps == 0).any():
            continue
        if (d[:-1] > gaps + 1).any() or (d[:-1] > gaps).mean() > 0.25:
            continue
        if np.median(jumps) > 5 or jumps.max() > 14 or np.ptp(p) < 3:
            continue
        a[:-1, 2] = np.minimum(d[:-1], gaps)
        pool.append(a)
        if len(pool) >= 4000:
            break
    if len(pool) < 2:
        raise ValueError("Not enough monophonic excerpts in MAESTRO train")
    print("Voice training pool", len(pool), "MAESTRO excerpts", flush=True)
    return pool


def numeric(model, features):
    """Export the fitted numerical splits and verify against sklearn."""
    forest = model._predictors
    size = max(len(tree.nodes) for level in forest for tree in level)
    trees = np.zeros((len(forest), len(forest[0]), size, 5), dtype=np.float64)
    for i, level in enumerate(forest):
        for j, tree in enumerate(level):
            nodes = tree.nodes
            trees[i, j, : len(nodes)] = np.column_stack(
                [nodes[k] for k in ("feature_idx", "num_threshold", "left", "right", "value")]
            )
    bias = model._baseline_prediction.ravel().copy()
    actual = np.array(
        [[voice.predict(row, trees, bias, k) for k in range(len(bias))] for row in features[:128]]
    )
    np.testing.assert_allclose(
        actual, model.decision_function(features[:128]).reshape(actual.shape), rtol=1e-7, atol=1e-7
    )
    return trees, bias


def fit(train, cfg, path):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits

    seed = cfg["seed"]
    pool = lines(train, seed)
    rng = np.random.default_rng(seed)
    # Reserve the same fraction of the train-only line pool for a synthetic check.
    n_check = max(1, round(len(pool) * 114 / 1064))
    X, Y, L, Z = samples(pool[:-n_check], 1500, rng)
    xx, yy, ll, zz = samples(pool[-n_check:], 100, rng)
    params = dict(
        max_iter=80,
        max_leaf_nodes=19,
        learning_rate=0.09,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=seed,
    )
    print("Fitting MAESTRO role and link trees", X.shape, L.shape, flush=True)
    with threadpool_limits(limits=3):
        role = HistGradientBoostingClassifier(**params).fit(X, Y)
        link = HistGradientBoostingClassifier(**params).fit(L, Z)
        rt, rb = numeric(role, xx)
        lt, lb = numeric(link, ll)
        metrics = np.array([role.score(xx, yy), link.score(ll, zz)])
    atomic_npz(
        path,
        role=rt,
        role_bias=rb,
        link=lt,
        link_bias=lb,
        train=train.signature,
        seed=seed,
        metrics=metrics,
        source_count=len(pool) - n_check,
    )

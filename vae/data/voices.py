"""Voice features and upper-line extraction using numeric tree ensembles."""

import numpy as np

from numba import njit, prange


@njit(cache=True)
def predict(features, trees, bias, k):
    value = bias[k]
    for b in range(len(trees)):
        node = 0
        while trees[b, k, node, 2] != 0:
            f = int(trees[b, k, node, 0])
            col = 2 if features[f] <= trees[b, k, node, 1] else 3
            node = int(trees[b, k, node, col])
        value += trees[b, k, node, 4]
    return value


@njit(cache=True)
def role_features(x, i):
    t, p, d = x[i]
    a = np.zeros(43)
    a[:5] = (p, d, min(4, d), int(t % 4 == 0), int(t % 2 == 0))
    for k in range(4):
        a[7 + 8 * k] = a[10 + 8 * k] = 36
    a[37:41] = 36
    for j in range(len(x)):
        dt, dp = x[j, 0] - t, x[j, 1] - p
        if dt < -32 or dt > 32:
            continue
        for k in range(4):
            if (
                (k == 0 and dt == 0)
                or (k == 1 and dt < 0 and dt + x[j, 2] > 0)
                or (k == 2 and abs(dt) <= 4)
                or (k == 3 and abs(dt) <= 12)
            ):
                u = 5 + 8 * k
                a[u + 6] += 1
                a[u + 7] += dp
                if dp != 0:
                    h = u if dp > 0 else u + 3
                    a[h] += 1
                    a[h + 1] = max(a[h + 1], abs(dp))
                    a[h + 2] = min(a[h + 2], abs(dp))
        if 0 < abs(dt) <= 6:
            u = 37 if dt > 0 else 39
            if abs(dt) <= 2:
                a[u] = min(a[u], abs(dp))
            a[u + 1] = min(a[u + 1], abs(dp))
        if 0 < dt < d and dp != 0:
            a[41 if dp > 0 else 42] += 1
    for k in range(4):
        a[12 + 8 * k] /= max(1.0, a[11 + 8 * k])
    return a


@njit(cache=True)
def link_features(x, i, j):
    t, p, d = x[i]
    u, q, e = x[j]
    f = np.zeros(14)
    f[:8] = (u - t, u - t - d, abs(u - t - d), abs(q - p), d, e, abs(d - e), q - p)
    f[8:12] = 36
    h = i
    while h > 0 and x[h - 1, 0] == t:
        h -= 1
    while h < len(x) and x[h, 0] <= u:
        dist1, dist2 = abs(x[h, 1] - p), abs(x[h, 1] - q)
        if x[h, 0] == t:
            f[11] = min(f[11], dist2)
        elif x[h, 0] == u:
            f[10] = min(f[10], dist1)
        else:
            f[8] = min(f[8], dist1)
            f[9] = min(f[9], dist2)
            f[12] += dist1 <= 4
            f[13] += dist2 <= 4
        h += 1
    return f


@njit(cache=True)
def lead(x, trees):
    role, bias, links, base = trees
    n = len(x)
    keep = np.zeros(n, np.bool_)
    if n == 0:
        return keep
    best, prev = np.empty(n), np.full(n, -1)
    for j in range(n):
        f = role_features(x, j)
        logits = np.array([predict(f, role, bias, k) for k in range(3)])
        prob = np.exp(logits - logits.max())
        s = max(0.001, min(0.999, prob[1] / prob.sum()))
        node = 0.55 + 0.68 * max(-4.0, min(3.0, np.log(s / (1 - s))))
        value = 0.0
        for i in range(j):
            dt = x[j, 0] - x[i, 0]
            gap = dt - x[i, 2]
            if dt == 0 or (gap < -1 and (gap < -5 or abs(x[j, 1] - x[i, 1]) > 7)):
                continue
            edge = -1.0
            if dt <= 12:
                z = predict(link_features(x, i, j), links, base, 0)
                edge = 1.65 / (1 + np.exp(-z)) - 0.96 - 0.20 * (gap < 0)
            if best[i] + edge > value:
                value = best[i] + edge
                prev[j] = i
        best[j] = node + value
    i = best.argmax()
    if best[i] > 0:
        while i >= 0:
            keep[i] = True
            i = prev[i]
    return keep


@njit(cache=True, parallel=True)
def select_batch(events, ptr, trees):
    selected = np.zeros(len(events), np.bool_)
    for b in prange(len(ptr) - 1):
        sl = slice(ptr[b], ptr[b + 1])
        selected[sl] = lead(events[sl], trees)
    return selected


def read_voice(path):
    with np.load(path, allow_pickle=False) as f:
        print(
            "Synthetic check accuracy (role, link)",
            f["metrics"].round(4),
            "train excerpts",
            int(f["source_count"]),
            flush=True,
        )
        return tuple(f[k] for k in ("role", "role_bias", "link", "link_bias"))

"""Token tracking and Bayesian clue extraction for packet learning."""
import numpy as np


def next_token(token, k, packets):
    """Token after doing action k: extend if known, else pair with previous, else restart."""
    ext = token + (k,)
    if ext in packets:
        return ext
    if token and (token[-1], k) in packets:
        return (token[-1], k)
    return (k,)


def rows(history, packets, gap=4):
    """Emit (token_before, k, s, y) per step, skipping actions seen in the last `gap` steps."""
    out = []
    for attempt in history:
        token = ()
        recent = []
        for s, k, y in attempt:
            if k not in recent:
                out.append((token, k, s, y))
            token = next_token(token, k, packets)
            recent.append(k)
            if len(recent) > gap:
                recent.pop(0)
    return out


def clues(history, packets, K, G, sd_drift=0.5, sd_base=2.0, sd_pair=2.0, noise=0.5):
    """Does an action do more after a certain token than it usually does? Common model of the change of the state: drift, usual effect of
    every action, extra effect of the known packets. Every other pair (token, action) is then added to it ALONE (one Schur step), so that
    it is compared with the action's usual effect. Returns base {k: (value, sd)} and pairs {(token, k): (value, z, n)}, along G[k]."""
    r = rows(history, packets)
    if not r:
        return {}, {}
    known = sorted({(t[:-1], t[-1]) for t in packets})
    R, F = len(r), 6 + K + len(known)
    X, Y, where = np.zeros((R, F)), np.zeros((R, 5)), {}
    for i, (token, k, s, y) in enumerate(r):
        X[i, 0] = 1.0
        X[i, 1:6] = (np.asarray(s, float) - 5.0) / 5.0
        X[i, 6 + k] = 1.0
        Y[i] = y
        if (token, k) in known:
            X[i, 6 + K + known.index((token, k))] = 1.0
        elif token:
            where.setdefault((token, k), []).append(i)
    prior = np.concatenate([np.full(6, sd_drift), np.full(K, sd_base), np.full(len(known), sd_pair)])
    C = np.linalg.inv(X.T @ X / noise ** 2 + np.diag(1 / prior ** 2))
    M = C @ X.T @ Y / noise ** 2
    start = np.array([x[2] for x in r], float)
    left = Y - (np.clip(start + X @ M, 0, 10) - start)             # not explained by the common model (the state stays in 0-10)
    unit = np.asarray(G, float) / np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-9)
    base = {k: (float(M[6 + k] @ unit[k]), float(np.sqrt(C[6 + k, 6 + k]))) for k in sorted({x[1] for x in r})}
    pairs = {}
    for c, (token, k) in enumerate(known):                         # the packets already found, to check that they hold
        i, n = 6 + K + c, int(X[:, 6 + K + c].sum())
        value = float(M[i] @ unit[k])
        pairs[(token, k)] = (value, value / float(np.sqrt(C[i, i])), n)
    for (token, k), ii in where.items():
        x = X[ii].sum(0)
        v = len(ii) / noise ** 2 + 1 / sd_pair ** 2 - x @ C @ x / noise ** 4
        value = float(left[ii].sum(0) @ unit[k] / noise ** 2 / v)
        pairs[(token, k)] = (value, value * float(np.sqrt(v)), len(ii))
    return base, pairs


def find_packets(history, packets, K, G, z_link=3.0, n_min=2, useful=0.6):
    """The packets after the new evidence: those that do not hold any more are dropped (with the longer ones built on them), then every
    action without a packet may get one, the pair with the strongest clue."""
    _, seen = clues(history, packets, K, G)
    bad = set()
    for t in packets:
        value, z, n = seen[(t[:-1], t[-1])]
        if n >= 3 and value + 2 * (value / z if z else 1.0) < useful:
            bad.add(t)
    keep = {t for t in packets if not any(t[:len(x)] == x for x in bad)}
    if keep != set(packets):
        _, seen = clues(history, keep, K, G)
    last, best = {t[-1] for t in keep}, {}
    for (token, k), (_, z, n) in seen.items():
        if z >= z_link and n >= n_min and k not in last and k not in token and token + (k,) not in bad and (k not in best or z > best[k][0]):
            best[k] = (z, token)
    return join(keep | {token + (k,) for k, (_, token) in best.items()})


def join(packets):
    """Compaction: a packet that starts with the last action of another one is attached to it, a-b and b-c become a-b and a-b-c."""
    out = set(packets)
    for _ in range(len(out)):
        for t in sorted(out):
            u = next((u for u in sorted(out) if u[-1] == t[0] and not set(u[:-1]) & set(t)), None)
            if u is not None:
                out.remove(t)
                out.add(u + t[1:])
                break
        else:
            break
    return out

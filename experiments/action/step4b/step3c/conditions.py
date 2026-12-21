"""Conditions: ages, in-order checks, walking attempts, Bayesian evidence, learning, routing."""
import numpy as np


def ages(done):
    """Dict action -> age (1 = just before) of the most recent in-order time; first 4 entries only."""
    out = {}
    for i, (k, ok) in enumerate(done[:4]):
        if ok and k not in out:
            out[k] = i + 1
    return out


def holds_alt(alt, age):
    """True if the last action of alt was just done in order and every other action of alt is in age."""
    return age.get(alt[-1], 99) == 1 and all(a in age for a in alt[:-1])


def in_order(k, age, need):
    """True if k is not in need or at least one of its alternatives holds."""
    if k not in need:
        return True
    return any(holds_alt(alt, age) for alt in need[k])


def walk(history, need, gap=4):
    """For every step of every attempt: (k, s, y, age, ok, recent), in order of time."""
    out = []
    for attempt in history:
        done = []
        ks = []
        for i, (s, k, y) in enumerate(attempt):
            age = ages(tuple(reversed(done)))
            ok = in_order(k, age, need)
            recent = k in ks[max(0, i - gap):i]
            out.append((k, s, y, age, ok, recent))
            done.append((k, ok))
            ks.append(k)
    return out


def _copy(need):
    return {k: list(v) for k, v in need.items()}


def _without(need, k, alt):
    """Copy of need with alt removed from need[k]; k removed if its list becomes empty."""
    rest = _copy(need)
    rest[k] = [a for a in rest[k] if a != alt]
    if not rest[k]:
        del rest[k]
    return rest


def _depends_on(k, alts, need):
    """True if k is, directly or through need, needed by an action of alts (would make a cycle)."""
    seen = set()
    stack = [a for alt in alts for a in alt]
    while stack:
        a = stack.pop()
        if a == k:
            return True
        if a in seen:
            continue
        seen.add(a)
        for alt in need.get(a, ()):
            stack.extend(alt)
    return False


class Evidence:
    """Bayesian linear regression over the non recent rows of walk."""

    def __init__(self, history, need, K, G, sd_drift=0.5, sd_base=2.0, sd_pair=2.0, noise=0.5):
        self.need = need
        self.K = K
        self.noise = noise
        self.sd_pair = sd_pair
        self.rows = [r for r in walk(history, need) if not r[5]]
        G = np.asarray(G, dtype=float)
        self.unit = G / np.maximum(np.linalg.norm(G, axis=1), 1e-9)[:, None]
        self.base = {}
        if not self.rows:
            return
        keys = sorted(need)
        X, Y, S = [], [], []
        for k, s, y, age, ok, _ in self.rows:
            row = [1.0] + list((np.asarray(s, dtype=float) - 5.0) / 5.0)
            row += [1.0 if j == k else 0.0 for j in range(K)]
            row += [1.0 if (a == k and ok) else 0.0 for a in keys]
            X.append(row)
            Y.append(np.asarray(y, dtype=float))
            S.append(np.asarray(s, dtype=float))
        X = np.array(X)
        self._X = X
        Y = np.array(Y)
        start = np.array(S)
        sd = np.array([sd_drift] * 6 + [sd_base] * K + [sd_pair] * len(keys))
        self.C = np.linalg.inv(X.T @ X / noise ** 2 + np.diag(1.0 / sd ** 2))
        M = self.C @ X.T @ Y / noise ** 2
        self.left = Y - (np.clip(start + X @ M, 0, 10) - start)
        seen = sorted({r[0] for r in self.rows})
        self.base = {k: (float(M[6 + k] @ self.unit[k]), float(np.sqrt(self.C[6 + k, 6 + k])))
                     for k in seen}

    def test(self, k, alt):
        """(value, z, n) for action k when alt holds on rows where k was not in order."""
        ii = [i for i, r in enumerate(self.rows)
              if r[0] == k and (not r[4] or k not in self.need) and holds_alt(alt, r[3])]
        n = len(ii)
        if n == 0:
            return (0.0, 0.0, 0)
        x = np.array(self._X[ii]).sum(0)
        v = n / self.noise ** 2 + 1 / self.sd_pair ** 2 - float(x @ self.C @ x) / self.noise ** 4
        value = float(self.left[ii].sum(0) @ self.unit[k]) / self.noise ** 2 / v
        return (value, value * float(np.sqrt(v)), n)

    def split(self, k, p, spread=2.0, t_min=4.0):
        """Action q explaining two different behaviors of k after p, or None."""
        idx = [i for i, r in enumerate(self.rows) if r[0] == k and holds_alt((p,), r[3])]
        if len(idx) < 2:
            return None
        e = self.left[idx] @ self.unit[k]
        if e.max() - e.min() < spread:
            return None
        best, bt = None, -np.inf
        for q in range(self.K):
            if q == k or q == p:
                continue
            present = np.array([q in self.rows[i][3] for i in idx])
            n1 = int(present.sum())
            n0 = len(idx) - n1
            if n1 == 0 or n0 == 0:
                continue
            t = (e[present].mean() - e[~present].mean()) / (self.noise * np.sqrt(1 / n1 + 1 / n0))
            if t > bt:
                best, bt = q, t
        return best if bt >= t_min else None


def learn(history, need, K, G, tested, z_link=2.5, n_min=2, useful=0.6):
    """Learn a new need dict from history by dropping, splitting and adding alternatives."""
    new = _copy(need)
    dropped = set()
    # a. split single alternatives first (a double prerequisite looks useless before it is split)
    for k in list(new.keys()):
        for alt in list(new[k]):
            if len(alt) == 1:
                ev = Evidence(history, _without(new, k, alt), K, G)
                q = ev.split(k, alt[0])
                if q is not None:
                    new[k][new[k].index(alt)] = (q, alt[0])
    # b. drop useless alternatives
    for k in list(new.keys()):
        for alt in list(new[k]):
            ev = Evidence(history, _without(new, k, alt), K, G)
            value, z, n = ev.test(k, alt)
            if n >= 3 and value + 2 * (value / z if z else 1.0) < useful:
                dropped.add((k, alt))
                new[k].remove(alt)
        if not new[k]:
            del new[k]
    # c. add new alternatives
    ev = Evidence(history, new, K, G)
    have = {(k, alt) for k in new for alt in new[k]}
    cand = {}
    for k, alt in tested:
        if k in alt or (k, alt) in have or (k, alt) in dropped:
            continue
        if len(alt) == 1 and any(len(a2) == 2 and a2[1] == alt[0] for a2 in new.get(k, [])):
            continue
        if _depends_on(k, [alt], new):
            continue
        value, z, n = ev.test(k, alt)
        if z >= z_link and n >= n_min:
            cand.setdefault(k, []).append((alt, z))
    for k, lst in cand.items():
        if not new.get(k):
            new[k] = [max(lst, key=lambda t: t[1])[0]]
        else:
            new[k].extend(alt for alt, _ in lst)
    return new


def route(k, need, age, depth=4):
    """Shortest list of actions to do now so that k can be done in order next, or None."""
    if in_order(k, age, need):
        return []
    if depth == 0:
        return None
    best = None
    for alt in need.get(k, ()):
        parts = []
        ok = True
        for j, a in enumerate(alt):
            if j < len(alt) - 1 and a in age:
                continue
            r = route(a, need, {}, depth - 1)
            if r is None:
                ok = False
                break
            parts.append(r)
            parts.append([a])
        if ok:
            r = [a for part in parts for a in part]
            if best is None or len(r) < len(best):
                best = r
    return best

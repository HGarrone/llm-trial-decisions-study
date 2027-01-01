"""Conditions: ages, in-order checks, walking attempts, Bayesian evidence, learning, routing."""
import numpy as np


def ages(done):
    """Dict action -> age (1 = just before) of the most recent in-order time; first 4 entries only."""
    out = {}
    for i, (k, ok) in enumerate(done[:4]):
        if ok and k not in out:
            out[k] = i + 1
    return out


def holds_alt(alt, age, dur=None):
    """True if the last action of alt was done in order at most dur[alt[-1]] actions ago, and every other action of alt is in age."""
    return age.get(alt[-1], 99) <= (dur or {}).get(alt[-1], 1) and all(a in age for a in alt[:-1])


def in_order(k, age, need, dur=None):
    """True if k is not in need or at least one of its alternatives holds."""
    if k not in need:
        return True
    return any(holds_alt(alt, age, dur) for alt in need[k])


def walk(history, need, gap=4, dur=None):
    """For every step of every attempt: (k, s, y, age, ok, recent), in order of time."""
    out = []
    for attempt in history:
        done = []
        ks = []
        for i, (s, k, y) in enumerate(attempt):
            age = ages(tuple(reversed(done)))
            ok = in_order(k, age, need, dur)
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


def need_key(need):
    """Hashable canonical form of a need dict (the order of the alternatives does not change Evidence)."""
    return tuple(sorted((k, tuple(sorted(tuple(a) for a in alts))) for k, alts in need.items()))


class EvidenceCache:
    """Rows of Evidence already built, per need, for the attempts already walked (exact: same rows)."""

    def __init__(self):
        self.entries = {}     # need_key -> dict(att=[attempt objects], rows=[...], X=[...], Y=[...], S=[...])
        self.used = set()

    def begin(self):
        """Call at the start of every learn(): drop the entries not used by the previous learn()."""
        for key in list(self.entries):
            if key not in self.used:
                del self.entries[key]
        self.used = set()

    def _attempt_rows(self, attempt, need, K, dur=None):
        keys = sorted(need)
        rows, X, Y, S = [], [], [], []
        for r in walk([attempt], need, dur=dur):
            if r[5]:
                continue                       # recent rows are left out, as in Evidence
            k, s, y, age, ok, _ = r
            row = [1.0] + list((np.asarray(s, dtype=float) - 5.0) / 5.0)
            row += [1.0 if j == k else 0.0 for j in range(K)]
            row += [1.0 if (a == k and ok) else 0.0 for a in keys]
            rows.append(r); X.append(row); Y.append(np.asarray(y, dtype=float)); S.append(np.asarray(s, dtype=float))
        return rows, X, Y, S

    def rows(self, history, need, K, dur=None):
        """(rows, X, Y, S) for all the attempts of history, as Evidence.__init__ builds them today."""
        key = (need_key(need), tuple(sorted((dur or {}).items())))
        self.used.add(key)
        e = self.entries.get(key)
        done = len(history) - 1                # the last attempt may still be growing: never keep it
        if (e is None or len(e["att"]) > done
                or any(e["att"][i] is not history[i] for i in range(len(e["att"])))):
            e = {"att": [], "rows": [], "X": [], "Y": [], "S": []}
            self.entries[key] = e
        for i in range(len(e["att"]), done):
            r, X, Y, S = self._attempt_rows(history[i], need, K, dur)
            e["rows"].extend(r); e["X"].extend(X); e["Y"].extend(Y); e["S"].extend(S)
            e["att"].append(history[i])
        if history:
            r, X, Y, S = self._attempt_rows(history[-1], need, K, dur)
            return e["rows"] + r, e["X"] + X, e["Y"] + Y, e["S"] + S
        return e["rows"], e["X"], e["Y"], e["S"]


class Evidence:
    """Bayesian linear regression over the non recent rows of walk."""

    def __init__(self, history, need, K, G, sd_drift=0.5, sd_base=2.0, sd_pair=2.0, noise=0.5, cache=None, dur=None):
        self.need = need
        self.K = K
        self.noise = noise
        self.dur = dur
        self.sd_pair = sd_pair
        self.Y = None
        if cache is None:
            self.rows = [r for r in walk(history, need, dur=dur) if not r[5]]
        else:
            self.rows, X, Y, S = cache.rows(history, need, K, dur=dur)
        G = np.asarray(G, dtype=float)
        self.unit = G / np.maximum(np.linalg.norm(G, axis=1), 1e-9)[:, None]
        self.base = {}
        if not self.rows:
            return
        keys = sorted(need)
        if cache is None:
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
        self.sd_vec = sd
        self.Y = Y
        self.C = np.linalg.inv(X.T @ X / noise ** 2 + np.diag(1.0 / sd ** 2))
        M = self.C @ X.T @ Y / noise ** 2
        self.left = Y - (np.clip(start + X @ M, 0, 10) - start)
        seen = sorted({r[0] for r in self.rows})
        self.base = {k: (float(M[6 + k] @ self.unit[k]), float(np.sqrt(self.C[6 + k, 6 + k])))
                     for k in seen}

    def log_evidence(self):
        """Log marginal likelihood of the linear Gaussian model of the fit, summed over the 5 outputs."""
        Y = self.Y
        if self.Y is None:
            return 0.0
        X = self._X
        n = X.shape[0]; s2 = self.noise ** 2
        logdetS0 = float(np.sum(np.log(self.sd_vec ** 2)))
        sign, logdetC = np.linalg.slogdet(self.C)
        total = 0.0
        for d in range(Y.shape[1]):
            y = Y[:, d]; b = X.T @ y / s2
            total += -0.5 * n * np.log(2 * np.pi * s2) - 0.5 * logdetS0 + 0.5 * logdetC - 0.5 * (y @ y / s2 - b @ self.C @ b)
        return float(total)

    def test(self, k, alt):
        """(value, z, n) for action k when alt holds on rows where k was not in order."""
        ii = [i for i, r in enumerate(self.rows)
              if r[0] == k and (not r[4] or k not in self.need) and holds_alt(alt, r[3], self.dur)]
        n = len(ii)
        if n == 0:
            return (0.0, 0.0, 0)
        x = np.array(self._X[ii]).sum(0)
        v = n / self.noise ** 2 + 1 / self.sd_pair ** 2 - float(x @ self.C @ x) / self.noise ** 4
        value = float(self.left[ii].sum(0) @ self.unit[k]) / self.noise ** 2 / v
        return (value, value * float(np.sqrt(v)), n)

    def split(self, k, p, spread=2.0, t_min=4.0):
        """Action q explaining two different behaviors of k after p, or None."""
        idx = [i for i, r in enumerate(self.rows) if r[0] == k and holds_alt((p,), r[3], self.dur)]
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


def learn(history, need, K, G, tested, z_link=2.5, n_min=2, useful=0.6, cache=None, consistent=False, dur=None):
    """Learn a new need dict from history by dropping, splitting and adding alternatives.
    consistent: avoid an add/drop oscillation of the same alternative. "add" (or True): add an alternative only if the
    drop rule of step b would keep it. "keep": drop an alternative only if it is also not significant (z < z_link)."""
    if cache is not None:
        cache.begin()
    new = _copy(need)
    dropped = set()
    # a. split single alternatives first (a double prerequisite looks useless before it is split)
    for k in list(new.keys()):
        for alt in list(new[k]):
            if len(alt) == 1:
                ev = Evidence(history, _without(new, k, alt), K, G, cache=cache, dur=dur)
                q = ev.split(k, alt[0])
                if q is not None:
                    new[k][new[k].index(alt)] = (q, alt[0])
    # b. drop useless alternatives
    for k in list(new.keys()):
        for alt in list(new[k]):
            ev = Evidence(history, _without(new, k, alt), K, G, cache=cache, dur=dur)
            value, z, n = ev.test(k, alt)
            if n >= 3 and value + 2 * (value / z if z else 1.0) < useful and not (consistent == "keep" and z >= z_link):
                dropped.add((k, alt))
                new[k].remove(alt)
        if not new[k]:
            del new[k]
    # c. add new alternatives
    ev = Evidence(history, new, K, G, cache=cache, dur=dur)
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
        if z >= z_link and n >= n_min and (consistent in (False, None, "keep") or value + 2 * (value / z if z else 1.0) >= useful):
            cand.setdefault(k, []).append((alt, z))
    for k, lst in cand.items():
        if not new.get(k):
            new[k] = [max(lst, key=lambda t: t[1])[0]]
        else:
            new[k].extend(alt for alt, _ in lst)
    return new


def learn_durations(history, need, K, G, dur=None, max_d=4, cache=None, min_log_bf=0.0, against_current=False):
    """For every action that is the last action of an alternative in need, choose its duration d in 1..max_d with
    the highest log evidence (other durations fixed; ties: the smaller d). One pass in sorted order of the actions.
    A d above 1 is kept only if its log evidence beats that of d = 1 by at least min_log_bf (ln of a Bayes factor);
    with against_current, the current d of the action (1 if none) takes the place of d = 1 (hysteresis).
    Returns a new dict with an entry for each such action."""
    new = dict(dur or {})
    preps = sorted({alt[-1] for alts in need.values() for alt in alts})
    for a in preps:
        best = None
        best_d = None
        le1 = None
        ref = int(new.get(a, 1)) if against_current else 1
        for d in range(1, max_d + 1):
            trial = dict(new)
            trial[a] = d
            le = Evidence(history, need, K, G, cache=cache, dur=trial).log_evidence()
            if d == ref:
                le1 = le
            if best is None or le > best:
                best, best_d = le, d
        new[a] = best_d if best - le1 >= min_log_bf else ref
    return new


def route(k, need, age, depth=4, dur=None):
    """Shortest list of actions to do now so that k can be done in order next, or None."""
    if in_order(k, age, need, dur):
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
            r = route(a, need, {}, depth - 1, dur)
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

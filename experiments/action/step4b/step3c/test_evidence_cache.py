"""EvidenceCache is exact: same rows, same learn, identity check on changed attempts, begin() drops entries."""
import numpy as np
from conditions import ages, holds_alt, in_order, walk, Evidence, learn, EvidenceCache

# helpers copied from test_conditions.py (it runs its asserts on import, so we do not import it)
need = {1: [(0,), (3,)], 2: [(1,)], 4: [(5, 1)]}
K = 8; G = np.zeros((K, 5)); G[:, 1] = 1.0; rng = np.random.default_rng(0)


def run(seqs):
    out = []
    for q in seqs:
        a, d = [], ()
        for k in q:
            s = np.full(5, 4.5); y = 0.3 * rng.standard_normal(5); ok = in_order(k, ages(d), need)
            y[1] += {1: 1.5 if ok else 0, 2: 3.0 if ok else -3.0, 4: 3.0 if ok else -3.0, 6: 1.0}.get(k, 0); a.append((s, k, y)); d = ((k, ok),) + d
        out.append(a)
    return out


h = run([rng.permutation(K) for _ in range(25)] + [[0, 1, 2, 6, 7], [3, 1, 2, 6, 7]] * 2)
C = [(k, (p,)) for k in range(K) for p in range(K) if p != k]
n1 = learn(h, {}, K, G, C)
n2 = learn(h, n1, K, G, C)

# 1. Same Evidence: with and without cache.
for nd in [{}, n1, n2]:
    a = Evidence(h, nd, K, G)
    b = Evidence(h, nd, K, G, cache=EvidenceCache())
    assert [(r[0], r[4], r[5]) for r in a.rows] == [(r[0], r[4], r[5]) for r in b.rows]
    assert np.array_equal(a._X, b._X) and np.array_equal(a.left, b.left) and np.array_equal(a.C, b.C)
    assert a.base == b.base

# 2. Same learn on a growing history, one cache for all steps.
hist = []
c = EvidenceCache()
nd = {}
for att in h:
    hist.append(att)
    assert learn(hist, nd, K, G, C) == learn(hist, nd, K, G, C, cache=c)
    nd = learn(hist, nd, K, G, C, cache=c)
ev1 = Evidence(hist, nd, K, G)
ev2 = Evidence(hist, nd, K, G, cache=EvidenceCache())
for k, alt in [(1, (0,)), (1, (3,)), (2, (1,)), (4, (5,))]:
    t1, t2 = ev1.test(k, alt), ev2.test(k, alt)
    assert t1[2] == t2[2] and abs(t1[0] - t2[0]) < 1e-12 and abs(t1[1] - t2[1]) < 1e-12

# 3. Changed history: the identity check must notice and the results must still be equal.
old0 = hist[0]
hist[0] = list(hist[0])
assert learn(hist, nd, K, G, C) == learn(hist, nd, K, G, C, cache=c)
for e in c.entries.values():
    if e["att"]:
        assert e["att"][0] is not old0

# 4. begin(): after a learn with cache there are entries; two begin() calls in a row drop them.
assert len(c.entries) >= 1
c.begin()
c.begin()
assert len(c.entries) == 0 and c.used == set()

print("ALL OK")
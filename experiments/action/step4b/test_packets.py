import numpy as np
from packets import next_token, rows, clues, find_packets
assert next_token((), 3, set()) == (3,) and next_token((1,), 2, {(1, 2)}) == (1, 2)
assert next_token((1, 2), 3, {(1, 2), (1, 2, 3)}) == (1, 2, 3) and next_token((0, 1), 2, {(0, 1), (1, 2)}) == (1, 2)
assert next_token((1, 2), 3, {(1, 2)}) == (3,)
z = np.zeros(5); h = [[(z, k, z) for k in (0, 1, 0, 2, 3, 4, 5, 0)]]
r = rows(h, {(0, 1)}); assert [(t, k) for t, k, _, _ in r] == [((), 0), ((0,), 1), ((0,), 2), ((2,), 3), ((3,), 4), ((4,), 5), ((5,), 0)], r
assert [t for t, k, _, _ in rows([[(z, 0, z), (z, 1, z), (z, 2, z)]], {(0, 1)})] == [(), (0,), (0, 1)]
assert clues([], set(), 6, np.ones((6, 5))) == ({}, {})
# chain 0 -> 1 -> 2: 1 gives trust +1.5 after 0 else nothing; 2 gives +3 after (0, 1) else -4; 3 always +1; 4, 5 nothing
K = 6; G = np.zeros((K, 5)); G[:, 1] = 1.0
rng = np.random.default_rng(0)
def run(seqs):
    out = []
    for q in seqs:
        a, s = [], np.full(5, 4.0); ok1 = False; prev = -1
        for k in q:
            y = 0.3 * rng.standard_normal(5) + np.array([.3, 0, 0, 0, 0])
            good = k == 1 and prev == 0
            y[1] += {1: 1.5 * good, 2: 3.0 if (prev == 1 and ok1) else -4.0, 3: 1.0}.get(k, 0.0)
            ok1 = good; a.append((s.copy(), k, y)); prev = k
        out.append(a)
    return out
h = run([rng.permutation(K) for _ in range(12)] + [[0, 1, 3, 4, 5]] * 2)
b, p = clues(h, set(), K, G); assert b[3][0] > 0.6 and b[2][0] < -2 and p[((0,), 1)][2] >= 2 and p[((0,), 1)][1] > 3, (b, p[((0,), 1)])
P = find_packets(h, set(), K, G); assert (0, 1) in P and all(x[-1] != 3 for x in P), P
h += run([[0, 1, 2, 3], [4, 0, 1, 2]]); Q = find_packets(h, {(0, 1)}, K, G); assert Q >= {(0, 1), (0, 1, 2)}, (Q, clues(h, {(0, 1)}, K, G)[1][((0, 1), 2)])
assert find_packets(h, Q, K, G) == Q
print("ok")

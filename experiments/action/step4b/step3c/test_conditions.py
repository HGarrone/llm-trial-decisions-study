import numpy as np
from conditions import ages, holds_alt, in_order, walk, Evidence, learn, route
assert ages(((3, True), (1, False), (3, True), (2, True), (5, True))) == {3: 1, 2: 4}
assert holds_alt((2,), {2: 1}) and not holds_alt((2,), {2: 2}) and holds_alt((5, 2), {2: 1, 5: 4}) and not holds_alt((5, 2), {2: 1})
need = {1: [(0,), (3,)], 2: [(1,)], 4: [(5, 1)]}
assert in_order(0, {}, need) and not in_order(1, {}, need) and in_order(1, {3: 1}, need)
z = np.zeros(5); w = walk([[(z, k, z) for k in (1, 2, 0, 1, 2, 1)]], need); assert [x[4] for x in w] == [False, False, True, True, True, False] and [x[5] for x in w] == [False, False, False, True, True, True]
assert route(2, need, {}) == [0, 1] and route(2, need, {1: 1}) == [] and route(4, need, {}) == [5, 0, 1] and route(4, need, {5: 2}) == [0, 1] and route(0, need, {}) == []
# world: 1 works after 0 or 3; 2 after 1 (in order); 4 after 1 only if 5 was done within the last 4; 6 does +1 alone; 7 nothing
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
ev = Evidence(h, {}, K, G); assert ev.base[6][0] > .5 and ev.test(1, (0,))[1] > 2.5 and ev.test(1, (3,))[1] > 2.5 and ev.test(1, (7,))[1] < 2.5 and ev.test(7, (7,)) == (0.0, 0.0, 0)
C = [(k, (p,)) for k in range(K) for p in range(K) if p != k]
n1 = learn(h, {}, K, G, C); assert len(n1[1]) == 1 and 6 not in n1, n1
n2 = learn(h, n1, K, G, C); assert set(n2[1]) == {(0,), (3,)}, n2
h += run([[0, 1, 2, 7], [3, 1, 2, 7]]); n3 = learn(h, n2, K, G, C); assert n3[2] == [(1,)], n3
h += run([[5, 0, 1, 4], [5, 3, 1, 4], [0, 1, 4], [3, 1, 4]]); bad = {**n3, 4: [(1,)]}; assert Evidence(h, n3, K, G).split(4, 1) == 5
n4 = learn(h, bad, K, G, []); assert n4[4] == [(5, 1)] and bad[4] == [(1,)], n4
assert 7 not in learn(h, {7: [(0,)]}, K, G, []) and 0 not in learn(h, n3, K, G, [(0, (1,))])
print("ok")

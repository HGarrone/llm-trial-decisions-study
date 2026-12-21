import numpy as np
from belief_map import BeliefMap, link_probs, mean_effects
from tied_refute import TiedRefutePolicy
V = ["hunger", "trust", "calm", "attention", "cooperation"]
K = 4
rules = {"a2_wrong": -0.25, "a3_wrong": -0.25, "context_wrong": -0.25, "loss_factor": 1.0, "fade_factor": 0.6, "recency": [0.5, 0.6, 0.7, 0.8]}
p = TiedRefutePolicy("x", V, list("abcd"), ["a", "b", "c", "d"], rules, seed=1)
p.start_episode(np.full(5, 5.0), None)
P = link_probs(p)
assert P.shape == (K, K) and np.allclose(np.diag(P), 0) and (P >= 0).all() and (P.sum(0) < 1).all() and (P.sum(0) > 0).all()
# action b (1) works only right after a (0): +3 on trust in order, -0.75 otherwise
goal = {"conds": [["trust", ">=", 9]], "text": "t"}
rng = np.random.default_rng(0)
for r in range(12):
    for seq in ([0, 1, 3], [2, 1, 3], [3, 1, 2]):
        p.start_episode(None, goal)
        s = np.full(5, 5.0)
        prev = -1
        for k in seq:
            ch = np.zeros(5)
            if k == 1:
                ch[1] = 3.0 if prev == 0 else -0.75
            p.observe(s, k, s + ch + 0.1 * rng.standard_normal(5), goal)
            prev = k
P = link_probs(p)
assert P[0, 1] > 0.9, P
E = mean_effects(p)
assert E.shape == (K, 5) and abs(E[1, 1] - 3) < 0.8, E
m = BeliefMap(list("abcd"), V)
add, rem = m.update(p)
assert (0, 1) in add and rem == [] and m.update(p) == ([], [])
assert "a -> b (" in m.text(E) and "Effects:" in m.text(E) and "trust +" in m.text(E) and "Effects" not in m.text()
m.edges = {(0, 1): 0.9, (1, 2): 0.6}
m.record([3, 0, 1, 2, 0, 1], True); m.record([0, 1, 3], False)
assert m.paths == {(0, 1, 2): [1, 1], (0, 1): [2, 1]}, m.paths
t = m.text()
assert "  a -> b: 1 of 2 attempts reached the goal" in t and t.index("a -> b (90%)") < t.index("b -> c (60%)")
assert "none yet" in BeliefMap(list("abcd"), V).text()
m.edges[(3, 2)] = 0.7
assert (3, 2) in m.update(p)[1] or link_probs(p)[3, 2] >= 0.2
print("ok")

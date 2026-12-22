import numpy as np
from tied_refute import tied_features, tied_grid, tied_factors
from refute_policy import condition_lists
from node_learn_policy import node_features, NodeLearnPolicy
K = 6; grid = tied_grid(K); nc, fc = condition_lists(5)
rules = {"a2_wrong": -0.5, "a3_wrong": -1.0, "context_wrong": -0.5, "loss_factor": 2.0}
F = tied_factors(rules); rec = [0.0, 0.25, 0.5, 0.75]; s = np.full(5, 5.0); mem = (-1, (), False)
a = tied_features(s, 2, mem, K, grid, nc, fc, rec, 0.3, F)
b = node_features(s, 2, mem, True, K, grid, nc, fc, rec, 0.3, F)
c = node_features(s, 2, mem, False, K, grid, nc, fc, rec, 0.3, F)
li, ni, fi = grid; free = (li == 0)
assert a.shape == b.shape == c.shape
assert np.allclose(a[free], b[free])                    # level 1, in order: same as before
assert np.allclose(b[:, :, :6], a[:, :, :6]) and np.allclose(b[:, :, 7], a[:, :, 7])
lvl3 = li >= K; lvl2 = (li >= 1) & (li < K); ctx = ni > 0
viol = np.array([not __import__("antibandit").holds(s, nc[n - 1]) if n else False for n in ni])
assert np.allclose(c[lvl2 & ~viol, 0, 6], F[1, 0] * np.where(fi[lvl2 & ~viol] > 0, 1, 1) * 1.0 * np.where(
    [f > 0 and __import__("antibandit").holds(s, fc[f - 1]) for f in fi[lvl2 & ~viol]], 0.3, 1.0))
assert np.allclose(c[lvl3 & ~viol, 0, 6], F[2, 0] * np.where(
    [f > 0 and __import__("antibandit").holds(s, fc[f - 1]) for f in fi[lvl3 & ~viol]], 0.3, 1.0))
assert np.allclose(b[viol], a[viol])                    # a need of the state not met: category 3 as before
assert hasattr(NodeLearnPolicy, "replay") and hasattr(NodeLearnPolicy, "features")

# COMPITO 24: avoid_noop — do not repeat an action that changed nothing
V = ["hunger", "trust", "calm", "attention", "cooperation"]
rules2 = {"a2_wrong": -0.25, "a3_wrong": -0.25, "context_wrong": -0.25, "loss_factor": 1.0,
          "fade_factor": 0.6, "recency": [0.5, 0.6, 0.7, 0.8]}
ids = texts = list("abcdefg")
goal = {"conds": [["cooperation", ">=", 8]], "text": "t"}
G = np.zeros((7, 5))
G[:, 4] = 0.6
G[2, 4] = 1.0


def make_learn(avoid_noop):
    p = NodeLearnPolicy("x", V, ids, texts, rules2, seed=3,
                        conditions={"guesses": [[{"name": "u", "from": ["a"], "to": ["c"]}]]},
                        raise_double=False, avoid_noop=avoid_noop)
    p.tau = 0.0
    p.chance = 0.0
    p.mean_effect = G
    p.sd[6] = 1.0
    p.new_partner()
    return p


p = make_learn(True)
s = np.full(5, 3.0)
p.start_episode(s, goal)

# 1. observe records a noop and clears it when the state changes
p.observe(s, 2, s.copy(), goal)
assert 2 in p.noop
p.observe(s, 3, s + 1, goal)
assert p.noop == set()

# 2. act replaces a noop action by another one, and keeps it when not a noop
import node_plan_policy
orig = node_plan_policy.NodePlanPolicy.act
node_plan_policy.NodePlanPolicy.act = lambda self, s, g: 2
p.noop = set(range(7)) - {5}
a = p.act(s, goal)
assert a == 5 and p.noop_avoided == 1
p.noop = {1}
assert p.act(s, goal) == 2
node_plan_policy.NodePlanPolicy.act = orig

# 3. with avoid_noop=False nothing changes
q = make_learn(False)
q.start_episode(s, goal)
q.observe(s, 2, s.copy(), goal)
assert q.noop == set()

print("ok")

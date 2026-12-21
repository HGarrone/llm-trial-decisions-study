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
print("ok")

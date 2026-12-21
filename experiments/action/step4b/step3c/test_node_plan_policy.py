from types import SimpleNamespace as N
import numpy as np
from node_plan_policy import NodePlanPolicy
F = np.array([[1.0, 1.0], [-1.0, 1.0], [-2.0, 2.0], [-0.5, 0.5]])
o = N(need={2: [(0,)]}, F=F, fade_factor=0.3, recency=[0.0, 0.25, 0.5, 0.75])
s = np.full(5, 5.0); w = np.zeros(8); w[6] = 2.0
ch = lambda j, mem, done, rule=(-1, 1, None, None), w=w: NodePlanPolicy.node_change(o, s, j, mem, done, rule, w, 0)
m0 = (-1, (), False)
assert np.isclose(ch(2, m0, ((0, True),)), 2.0)                       # in order for the nodes
assert np.isclose(ch(2, m0, ()), -2.0)                                # out of order, second step
assert np.isclose(ch(2, m0, (), (-1, 3, None, None)), -4.0)           # out of order, the sampled rule says third step
assert np.isclose(ch(1, m0, ()), 2.0)                                 # no node: the refutation's category (level 1)
assert np.isclose(ch(1, (5, (5,), True), (), (5, 2, None, None)), 2.0)  # no node, linked rule in order
assert np.isclose(ch(1, m0, (), (5, 2, None, None)), -2.0)            # no node, linked rule out of order
w2 = w.copy(); w2[7] = -1.0
assert np.isclose(ch(1, (1, (1,), True), (), w=w2), -1.0)             # repeated at once: recency 0 and annoyance
assert hasattr(NodePlanPolicy, "act")
print("ok")

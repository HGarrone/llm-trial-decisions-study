import numpy as np
from belief_map import link_probs
from link_test_policy import LinkTestPolicy
from tied_refute import TiedRefutePolicy
V = ["hunger", "trust", "calm", "attention", "cooperation"]
rules = {"a2_wrong": -0.25, "a3_wrong": -0.25, "context_wrong": -0.25, "loss_factor": 1.0, "fade_factor": 0.6, "recency": [0.5, 0.6, 0.7, 0.8]}
K = 6; goal = {"conds": [["trust", ">=", 9]], "text": "t"}
G = np.zeros((K, 5)); G[4, 1] = 2.0; G[2, 1] = 1.0
def make(cls=LinkTestPolicy, **kw):
    p = cls("x", V, list("abcdef"), list("abcdef"), rules, seed=3, **kw); p.tau = 0.0; p.mean_effect = G; p.sd[6] = 1.0; p.new_partner(); return p
rng = np.random.default_rng(0)
def attempt(p, n=5):                     # e (4) gives trust +2 only right after d (3), otherwise nothing; the rest does nothing
    s = np.full(5, 4.0); p.start_episode(s, goal); acts = []; prev = -1
    for _ in range(n):
        k = p.act(s, goal); ch = np.zeros(5)
        if k == 4 and prev == 3: ch[1] = 2.0
        s2 = np.clip(s + ch + 0.1 * rng.standard_normal(5), 0, 10); p.observe(s, k, s2, goal); s = s2; prev = k; acts.append(k)
        if s[1] >= 9: break
    return acts
p = make(); s = np.full(5, 4.0); p.start_episode(s, goal)
assert np.allclose(p.benefit(s, goal), [0, 0, 1, 0, 2, 0]) and p.fails == 0
P = link_probs(p); assert p.pick_effect(s, goal, P) == 4 and p.candidates(4) == [0, 1, 2, 3, 5]
Q = np.zeros((K, K)); Q[5, 4] = 0.2; assert p.pick_cause(s, goal, 4, Q) == 5
Q[0, 5] = 0.9; assert p.prepare(5, Q) == [0, 5] and p.prepare(3, Q) == [3]
Q[2, 4] = 0.7; assert p.pick_effect(s, goal, Q) == 2
a, b = make(TiedRefutePolicy), make(stall=10**6)
for _ in range(4):
    st = rng.bit_generator.state; x = attempt(a); rng.bit_generator.state = st; assert attempt(b) == x
assert b.fails == 3 and not b.test_log and b.count.sum() == 16
for ch in ("belief", "random"):
    p = make(chooser=ch)
    for i in range(40): attempt(p)
    assert p.test_log and {"a", "b", "before", "after"} <= set(p.test_log[0]) and link_probs(p)[3, 4] > 0.5, (ch, link_probs(p)[3, 4], p.test_log)
p = make(); p.start_episode(s, goal); p.observe(s, 0, np.full(5, 9.5), goal); p.start_episode(s, goal); assert p.fails == 0
p.start_episode(s, goal); assert p.fails == 1
try: make(chooser="zzz").pick_cause(s, goal, 4, Q); assert False
except ValueError: pass
print("ok")

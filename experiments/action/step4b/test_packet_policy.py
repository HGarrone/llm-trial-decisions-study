import numpy as np
from belief_map import link_probs
from packet_policy import PacketPolicy
from tied_refute import TiedRefutePolicy
from world import goal_distance
V = ["hunger", "trust", "calm", "attention", "cooperation"]
rules = {"a2_wrong": -0.25, "a3_wrong": -0.25, "context_wrong": -0.25, "loss_factor": 1.0, "fade_factor": 0.6, "recency": [0.5, 0.6, 0.7, 0.8]}
K = 7; goal = {"conds": [["cooperation", ">=", 8]], "text": "t"}
G = np.zeros((K, 5)); G[:, 4] = 0.6; G[2, 4] = 1.0
def make(cls=PacketPolicy, **kw):
    p = cls("x", V, list("abcdefg"), list("abcdefg"), rules, seed=3, **kw); p.tau = 0.0; p.mean_effect = G; p.sd[6] = 1.0; p.new_partner(); return p
rng = np.random.default_rng(0)
def attempt(p, n=14):    # chain 4 -> 1 -> 2: 1 gives +1.2 after 4, 2 gives +3 after (4, 1) else -3; the others nothing
    s = np.full(5, 3.0); p.start_episode(s, goal); acts = []; prev = -1; ok1 = False; w = 0
    for _ in range(n):
        k = p.act(s, goal); ch = 0.3 * rng.standard_normal(5); good = k == 1 and prev == 4; f = 0.2 if k in acts[-4:] else 1
        if good: ch[4] += 1.2 * f
        if k == 2: ch[4] += 3.0 * f if (prev == 1 and ok1) else -3.0 * f
        s2 = np.clip(s + ch, 0, 10); p.observe(s, k, s2, goal); w += s2[4] < s[4] - .5; s = s2; prev = k; ok1 = good; acts.append(k)
        if s[4] >= 8: return acts, 1
        if w == 3: break
    return acts, 0
a, b = make(TiedRefutePolicy), make(stall=10**6)
for _ in range(4):
    st = rng.bit_generator.state; x = attempt(a); rng.bit_generator.state = st; assert attempt(b) == x
assert b.n_explore == 0 and len(b.history) == 4
for L in (None, {"e>b": 1.0, "b>c": 1.0}):
    rng = np.random.default_rng(5); p = make(pair_prior=L); r = [attempt(p)[1] for _ in range(40)]
    print("found", p.explore_log, "explored", p.n_explore, "success", sum(r))
    assert (4, 1) in p.packets and (4, 1, 2) in p.packets, p.packets
    P = link_probs(p); assert P[4, 1] > .9 and P[1, 2] > .9 and sum(r[-10:]) >= 8, (P[4, 1], P[1, 2], r)
p = make(); p.start_episode(np.full(5, 3.0), goal); s = np.full(5, 3.0)
assert p.score((0,), 0, s, goal) == 0 and abs(p.score((0,), 2, s, goal) - .5 * 1.2 / 2) < 1e-9
p.token = (0,); assert abs(p.score((0,), 2, s, goal) - .5 * 1.2) < 1e-9; p.recent = [5, 2]; assert p.score((0,), 2, s, goal) == 0
print("ok")

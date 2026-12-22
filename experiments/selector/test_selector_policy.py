import numpy as np

from packet_policy import PacketPolicy
from selector_policy import SelectorPolicy

V = ["hunger", "trust", "calm", "attention", "cooperation"]
rules = {"a2_wrong": -0.25, "a3_wrong": -0.25, "context_wrong": -0.25, "loss_factor": 1.0, "fade_factor": 0.6,
         "recency": [0.5, 0.6, 0.7, 0.8]}
K = 7
ids = texts = list("abcdefg")
goal = {"conds": [["cooperation", ">=", 8]], "text": "t"}
G = np.zeros((K, 5))
G[:, 4] = 0.6
G[2, 4] = 1.0


def make(mode, seed=3):
    p = SelectorPolicy("x", V, list("abcdefg"), list("abcdefg"), rules, seed=seed, mode=mode)
    p.tau = 0.0
    p.chance = 0.0
    p.mean_effect = G
    p.sd[6] = 1.0
    p.new_partner()
    return p


def step(s, k, rng):
    ch = 0.3 * rng.standard_normal(5)
    if k == 2:
        ch[4] += 1.0
    return np.clip(s + ch, 0, 10)


def attempt(p, rng, n=12):
    acts = []
    s = np.full(5, 3.0)
    p.start_episode(s, goal)
    for _ in range(n):
        k = p.act(s, goal)
        acts.append(int(k))
        s2 = step(s, k, rng)
        p.observe(s, k, s2, goal)
        s = s2
        if s[4] >= 8:
            break
    return acts


# 1. Forwarding
p = make("select")
assert p.order.sd[6] == 1.0 and p.order.tau == 0.0
assert p.bandit is not None
assert np.allclose(p.order.mean_effect, G)
assert p.belief is p.order.belief

# 2. Bad mode
try:
    SelectorPolicy("x", V, ids, texts, rules, seed=3, mode="xyz")
    raise AssertionError("no ValueError")
except ValueError:
    pass

# 3. order_score of a fresh policy
q = p.order_score()
assert isinstance(q, float) and 0.0 <= q <= 1.0

# 4. Mode "order" matches a plain PacketPolicy
plain = PacketPolicy("x", V, ids, texts, rules, seed=3)
plain.tau = 0.0
plain.mean_effect = G
plain.sd[6] = 1.0
plain.new_partner()
sel = make("order")
r1 = np.random.default_rng(7)
r2 = np.random.default_rng(7)
a1 = [attempt(sel, r1) for _ in range(5)]
a2 = [attempt(plain, r2) for _ in range(5)]
assert a1 == a2, (a1, a2)

# 5. Mode "bandit"
sel = make("bandit")
rng = np.random.default_rng(11)
for _ in range(3):
    attempt(sel, rng)
assert len(sel.choice_log) == 3
assert all(e["arm"] == "bandit" for e in sel.choice_log)

# 6. Mode "select"
sel = make("select")
rng = np.random.default_rng(13)
for _ in range(30):
    attempt(sel, rng)
assert len(sel.choice_log) == 30
assert all(e["arm"] in ("order", "bandit") for e in sel.choice_log)
assert sel.plays["order"] + sel.plays["bandit"] == 29
assert all(e["success"] in (0, 1) for e in sel.choice_log[:-1])
assert len(sel.observe_ms) > 0

# 7. Thompson prior
sel = make("select")
sel.prior_weight = 1000.0
sel.bias = 0.0
sel.order_score = lambda: 1.0
assert sum(sel.choose() == "order" for _ in range(50)) >= 45
sel.order_score = lambda: 0.0
assert sum(sel.choose() == "bandit" for _ in range(50)) >= 45

print("OK")
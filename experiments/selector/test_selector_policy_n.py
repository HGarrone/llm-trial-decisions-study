import numpy as np

from packet_policy import PacketPolicy
from selector_policy import SelectorPolicy as RefSelector
from selector_policy_n import SelectorPolicy
from tied_refute import TiedRefutePolicy

V = ["hunger", "trust", "calm", "attention", "cooperation"]
rules = {"a2_wrong": -0.25, "a3_wrong": -0.25, "context_wrong": -0.25, "loss_factor": 1.0, "fade_factor": 0.6,
         "recency": [0.5, 0.6, 0.7, 0.8]}
K = 7
ids = texts = list("abcdefg")
goal = {"conds": [["cooperation", ">=", 8]], "text": "t"}
G = np.zeros((K, 5))
G[:, 4] = 0.6
G[2, 4] = 1.0


def make_n(seed=3, mode="select", arms=("order", "bandit"), **kw):
    p = SelectorPolicy("x", V, list("abcdefg"), list("abcdefg"), rules, seed=seed, mode=mode, arms=arms, **kw)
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


# 1. arms=("order", "bandit"), mode="select": same choices and actions as selector_policy.SelectorPolicy
sel = make_n()
ref = RefSelector("x", V, list("abcdefg"), list("abcdefg"), rules, seed=3)
ref.tau = 0.0
ref.chance = 0.0
ref.mean_effect = G
ref.sd[6] = 1.0
ref.new_partner()
r1 = np.random.default_rng(13)
r2 = np.random.default_rng(13)
for _ in range(30):
    a1 = attempt(sel, r1)
    a2 = attempt(ref, r2)
    assert a1 == a2, (a1, a2)
assert [e["arm"] for e in sel.choice_log] == [e["arm"] for e in ref.choice_log]

# 2. mode="order" matches a plain PacketPolicy
plain = PacketPolicy("x", V, ids, texts, rules, seed=3)
plain.tau = 0.0
plain.chance = 0.0
plain.mean_effect = G
plain.sd[6] = 1.0
plain.new_partner()
sel = make_n(mode="order")
r1 = np.random.default_rng(7)
r2 = np.random.default_rng(7)
a1 = [attempt(sel, r1) for _ in range(5)]
a2 = [attempt(plain, r2) for _ in range(5)]
assert a1 == a2, (a1, a2)

# 2b. mode="refute" matches a plain TiedRefutePolicy built with the same base arguments
plain = TiedRefutePolicy("x", V, ids, texts, rules, seed=3)
plain.tau = 0.0
plain.chance = 0.0
plain.mean_effect = G
plain.sd[6] = 1.0                      # the selector writes sd on every structure arm
plain.new_partner()
sel = make_n(mode="refute", arms=("order", "refute", "bandit"))
r1 = np.random.default_rng(7)
r2 = np.random.default_rng(7)
a1 = [attempt(sel, r1) for _ in range(5)]
a2 = [attempt(plain, r2) for _ in range(5)]
assert a1 == a2, (a1, a2)

# 3. Freeze switches off a losing arm: never chosen again, observe no longer called
sel = make_n(arms=("order", "refute", "bandit"), freeze=True, freeze_p=0.5, freeze_min=1)
counters = {}
for arm in ("order", "refute"):
    p = sel.arms[arm]
    inner = p.observe

    def make_counted(inner, box):
        def counted(s, k, s_next, g):
            box[0] += 1
            inner(s, k, s_next, g)
        return counted

    n = [0]
    counted = make_counted(inner, n)
    p.observe = counted
    counters[arm] = n
rng = np.random.default_rng(17)
frozen_at = {}
for _ in range(25):
    attempt(sel, rng)
    for e in sel.freeze_log:
        if e["arm"] not in frozen_at:
            frozen_at[e["arm"]] = counters[e["arm"]][0] if e["arm"] in counters else None
assert sel.freeze_log, "freeze_log is empty"
switched = {e["arm"] for e in sel.freeze_log}
assert switched, "no arm switched off"
for e in sel.freeze_log:
    assert all(entry["arm"] != e["arm"] for entry in sel.choice_log[e["attempt"]:]), e
before = {arm: counters[arm][0] for arm in switched if arm in counters}
for _ in range(10):
    attempt(sel, rng)
for arm, n in before.items():
    assert counters[arm][0] == n, (arm, n, counters[arm][0])
assert all(e["p_best"] < 0.5 for e in sel.freeze_log)

# 4. ValueError cases
for kwargs in (dict(arms=("order", "xyz")), dict(arms=("bandit",)), dict(mode="refute", arms=("order", "bandit"))):
    try:
        SelectorPolicy("x", V, ids, texts, rules, seed=3, **kwargs)
        raise AssertionError("no ValueError for %s" % kwargs)
    except ValueError:
        pass

# 5. case_prior pseudo-counts: a strong prior on "bandit" makes choose() almost always pick it,
#    without touching the real win/play counters
p = make_n(arms=("order", "bandit"), case_prior={"bandit": [60.0, 60.0], "order": [0.0, 60.0]})
picked = [p.choose() for _ in range(20)]
assert sum(1 for c in picked if c == "bandit") >= 18, picked
assert p.wins == {"order": 0, "bandit": 0}
assert p.plays == {"order": 0, "bandit": 0}

# 6. packet_memory: known packets of length >= 2 are added to the order and nodes arms' packets
p = make_n(arms=("order", "bandit"), packet_memory=[["a", "c"], ["b", "z"], ["d"]])
assert p.arms["order"].packets == {(0, 2)}, p.arms["order"].packets

# 7. with the new options at their defaults the behaviour is unchanged
p1 = make_n(seed=4)
p2 = make_n(seed=4, case_prior=None, packet_memory=None)
c1 = [p1.choose() for _ in range(15)]
c2 = [p2.choose() for _ in range(15)]
assert c1 == c2, (c1, c2)

print("OK")
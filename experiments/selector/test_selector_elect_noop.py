import numpy as np

from selector_policy_n import SelectorPolicy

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


# 1. Options off = before: same actions with the new parameters left off
p1 = make_n(arms=("order", "refute", "bandit"))
p2 = make_n(arms=("order", "refute", "bandit"), elect=False, avoid_noop=False, freeze=False)
r1 = np.random.default_rng(21)
r2 = np.random.default_rng(21)
a1 = [attempt(p1, r1) for _ in range(15)]
a2 = [attempt(p2, r2) for _ in range(15)]
assert a1 == a2, (a1, a2)

# 2. Freeze unchanged: same actions and same freeze_log with the new options off
p1 = make_n(arms=("order", "refute", "bandit"), freeze=True)
r1 = np.random.default_rng(21)
a1 = [attempt(p1, r1) for _ in range(15)]
f1 = list(p1.freeze_log)
p2 = make_n(arms=("order", "refute", "bandit"), freeze=True, elect=False, avoid_noop=False)
r2 = np.random.default_rng(21)
a2 = [attempt(p2, r2) for _ in range(15)]
f2 = list(p2.freeze_log)
assert a1 == a2, (a1, a2)
assert f1 == f2, (f1, f2)

# 3. Elect: a very probably best arm with enough plays becomes the only active arm
p = make_n(arms=("order", "refute", "bandit"), elect=True)
p.plays = {"order": 20, "refute": 20, "bandit": 20}
p.wins = {"order": 20, "refute": 0, "bandit": 0}
p.maybe_elect()
assert p.active == ["order"], p.active
assert len(p.elect_log) == 1, p.elect_log

p = make_n(arms=("order", "refute", "bandit"), elect=True)
p.plays = {"order": 5, "refute": 20, "bandit": 20}
p.wins = {"order": 5, "refute": 0, "bandit": 0}
p.maybe_elect()
assert len(p.active) == 3, p.active

# 4. Avoid noop, with a stub arm
class Stub:
    def __init__(self): self.queue = [1, 2]
    def act(self, s, goal): return 2
    def observe(self, s, k, s_next, goal): pass
    def start_episode(self, s, goal): pass
    def new_partner(self): pass

p = make_n(arms=("order", "bandit"), mode="order", avoid_noop=True)
stub = Stub()
p.arms["order"] = stub
p.current = "order"
s = np.full(5, 3.0)
p.start_episode(s, goal)                 # gives the bandit arm its effects, as a real run does
p.observe(s, 2, s.copy(), goal)          # action 2 changed nothing
assert p.noop == {2}, p.noop
a = p.act(s, goal)
assert a != 2 and p.noop_avoided == 1 and stub.queue == [], (a, p.noop_avoided, stub.queue)
p.observe(s, a, s + 1.0, goal)           # the state changed
assert p.noop == set() and p.act(s, goal) == 2

print("ALL OK")
import numpy as np
from tied_refute import TiedRefutePolicy
from watch_policy import WatchedPolicy
from world import goal_distance
V = ["hunger", "trust", "calm", "attention", "cooperation"]
rules = {"a2_wrong": -0.25, "a3_wrong": -0.25, "context_wrong": -0.25, "loss_factor": 1.0, "fade_factor": 0.6, "recency": [0.5, 0.6, 0.7, 0.8]}
K = 5
def make(cls, **kw):
    p = cls("x", V, list("abcde"), list("abcde"), rules, seed=3, **kw); p.tau = 0.0; return p
goal = {"conds": [["trust", ">=", 8]], "text": "t"}
def train(p, n=8):
    rng = np.random.default_rng(0)
    for _ in range(n):
        for seq in ([0, 1, 3], [2, 1, 4], [4, 3, 0]):
            p.start_episode(None, goal); s = np.full(5, 5.0); prev = -1
            for k in seq:
                ch = np.zeros(5)
                if k == 1: ch[1] = 2.5 if prev == 0 else -0.6
                p.observe(s, k, np.clip(s + ch + 0.2 * rng.standard_normal(5), 0, 10), goal); prev = k
a, b = make(TiedRefutePolicy), make(WatchedPolicy, theta=0.0)
train(a); train(b)
rng = np.random.default_rng(1)
for _ in range(25):                      # theta 0: identical to the current method; plan == act
    s = rng.uniform(1, 7, 5); a.start_episode(s, goal); b.start_episode(s, goal)
    for _ in range(3):
        w = b.draw_world(0, np.random.default_rng(0))
        x, y = a.act(s, goal), b.act(s, goal)
        assert x == y == b.plan(s, b.memory, goal, w), (x, y)
        s2 = np.clip(s + rng.normal(0, .5, 5), 0, 10); a.observe(s, x, s2, goal); b.observe(s, x, s2, goal); s = s2
assert b.belief.tau == 0.0 and len(b.watch_log) == 25 and not any(l["changed"] for l in b.watch_log)
c = make(WatchedPolicy, theta=0.0); train(c); c.start_episode(None, goal)
s = np.array([5, 4.5, 5, 5, 5.0]); w = c.draw_world(0, c.watch_rng)
path, ok = c.imagine(s, c.memory, goal, w)
assert ok and 0 in path and 1 in path and len(path) <= 16, path
good = c.path_chance(path, s, c.memory, goal, [w] * 20); bad = c.path_chance([2], s, c.memory, goal, [w] * 20)
assert good > 0.4 and bad == 0.0, (good, bad)
assert isinstance(c.path_chance(path, s, c.memory, goal, [c.draw_world(1.0, c.watch_rng) for _ in range(5)]), float)
d = make(WatchedPolicy, theta=1.1, n_tries=3); train(d); d.start_episode(s, goal)
k = d.act(s, goal); assert 0 <= k < K and d.world is not None and d.watch_log[-1]["changed"] and k == d.plan(s, d.memory, goal, d.world)
keep = d.world; d.observe(s, k, s, goal); d.act(s, goal); assert d.world is keep and len(d.watch_log) == 1
d.start_episode(s, goal); assert d.world is None
print("ok")

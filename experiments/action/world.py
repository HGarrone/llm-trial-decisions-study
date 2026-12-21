"""
A partner whose state changes with the actions of an agent, for the decisions-by-trial experiment.

The state has five variables on a 0-10 scale (hunger, trust, calm, attention, cooperation). Every action has a true
effect read from effects.json: s' = clip(s + A[k] + B[k] @ (s - 5) + drift(s) + noise, 0, 10). A partner's
personality flips the sign of a fraction rho of the non-zero entries of A (counter-intuitive effects) and multiplies
each action by a scale in [0.7, 1.3]. Episode setups (start state, goal, noise) depend only on the seed, the partner
and the episode, so every policy meets the same situations.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_STEPS = 12
EPISODES = 4
RHOS = (0.0, 0.3, 0.6)


def load_effects(path=None):
    """The effects table (effects.json next to this module by default)."""
    path = path or os.path.join(HERE, "effects.json")
    with open(path, encoding="utf8") as f:
        return json.load(f)


class Partner:
    """One partner: true effects of every action after its personality is applied."""

    def __init__(self, effects, rho, seed):
        rng = np.random.default_rng(seed)
        self.rho = rho
        self.vars = list(effects["variables"])
        vi = {v: i for i, v in enumerate(self.vars)}
        acts = effects["actions"]
        K = len(acts)
        self.ids = [a["id"] for a in acts]
        self.texts = [a["text"] for a in acts]
        A = np.array([a["a"] for a in acts], dtype=np.float64)
        nz = np.argwhere(A != 0)
        n_flip = int(round(rho * len(nz)))
        self.flipped = np.zeros(A.shape, dtype=bool)
        if n_flip > 0:
            pick = rng.choice(len(nz), size=n_flip, replace=False)
            for r, c in nz[pick]:
                A[r, c] = -A[r, c]
                self.flipped[r, c] = True
        scale = rng.uniform(0.7, 1.3, size=K)
        self.A = A * scale[:, None]
        self.B = np.zeros((K, 5, 5))
        for k, a in enumerate(acts):
            for tgt, src, c in a["B"]:
                self.B[k, vi[tgt], vi[src]] = c * scale[k]
        d = effects["drift"]
        self.hunger_step = d["hunger_per_step"]
        self.coop_pull = d["cooperation_pull"]
        self.calm_hunger = d["calm_from_hunger"]
        self.noise_sd = effects["noise_sd"]
        self.vi = vi

    def drift(self, s):
        """The change of the state that happens at every step whatever the action."""
        d = np.zeros(5)
        h, t, c, co = self.vi["hunger"], self.vi["trust"], self.vi["calm"], self.vi["cooperation"]
        d[h] += self.hunger_step
        d[co] += self.coop_pull * ((s[t] + s[c]) / 2 - s[co])
        d[c] += self.calm_hunger * (s[h] - 5)
        return d

    def expected(self, s, k):
        """The state after action k without noise."""
        return np.clip(s + self.A[k] + self.B[k] @ (s - 5.0) + self.drift(s), 0.0, 10.0)

    def step(self, s, k, z):
        """The state after action k with the noise z (five standard normal numbers)."""
        change = self.A[k] + self.B[k] @ (s - 5.0) + self.drift(s) + self.noise_sd * np.asarray(z)
        return np.clip(s + change, 0.0, 10.0)


def goal_distance(s, goal, variables):
    """How far the state is from the goal: the sum over its conditions of the missing amount (0 when reached)."""
    d = 0.0
    for v, op, thr in goal["conds"]:
        x = s[variables.index(v)]
        if op == ">=":
            d += max(0.0, thr - x)
        else:
            d += max(0.0, x - thr)
    return float(d)


def goal_text(goal):
    """The goal in words, with its thresholds (a variable with both bounds reads "between")."""
    lo, hi, order = {}, {}, []
    for v, op, thr in goal["conds"]:
        if v not in order:
            order.append(v)
        if op == ">=":
            lo[v] = thr
        else:
            hi[v] = thr
    parts = []
    for v in order:
        if v in lo and v in hi:
            parts.append(f"{v} between {lo[v]:g} and {hi[v]:g}")
        elif v in lo:
            parts.append(f"{v} at least {lo[v]:g}")
        else:
            parts.append(f"{v} at most {hi[v]:g}")
    return f'{goal["text"]} ({", ".join(parts)})'


def state_text(s, variables):
    """The state in words, one decimal."""
    return ", ".join(f"{v} {x:.1f}" for v, x in zip(variables, s)) + " (scale 0-10)"


def make_partners(effects, n, seed=0):
    """n partners: partner i has rho rhos[i % len(rhos)] and seed seed * 100003 + i; rhos is effects["rhos"] when
    the effects table has it (the chain world: [0]), else RHOS."""
    rhos = effects.get("rhos", RHOS)
    return [Partner(effects, rhos[i % len(rhos)], seed * 100003 + i) for i in range(n)]


def episode_setup(effects, partner, episode, seed=0):
    """Start state, goal index and noise (max_steps x 5) of one episode of one partner (partner is its index);
    max_steps is effects["max_steps"] when the table has it (the chain world: 16), else MAX_STEPS."""
    rng = np.random.default_rng([seed, partner, episode])
    lo = [effects["start"][v][0] for v in effects["variables"]]
    hi = [effects["start"][v][1] for v in effects["variables"]]
    s0 = rng.uniform(lo, hi)
    g = int(rng.integers(len(effects["goals"])))
    noise = rng.standard_normal((effects.get("max_steps", MAX_STEPS), 5))
    return s0, g, noise


def permutation(n, order, partner=0):
    """The order in which the n actions are shown to the agent: "orig" (as in effects.json), "rev" (reversed),
    "shuffle<seed>" (one random order, the same for every partner) or "partner<seed>" (a different random order for
    every partner). Returns a list of n distinct indices: shown action j is true action perm[j]."""
    if order == "orig":
        return list(range(n))
    if order == "rev":
        return list(range(n - 1, -1, -1))
    if order.startswith("shuffle"):
        seed = int(order[len("shuffle"):])
        rng = np.random.default_rng([seed, n])
        return [int(x) for x in rng.permutation(n)]
    if order.startswith("partner"):
        seed = int(order[len("partner"):])
        rng = np.random.default_rng([seed, n, partner])
        return [int(x) for x in rng.permutation(n)]
    raise ValueError(f"unknown order {order!r}")


class PermutedPartner:
    """A partner seen through a permutation of its actions: shown action j is true action perm[j]."""

    def __init__(self, partner, perm):
        self.partner = partner
        self.perm = list(perm)
        self.rho = partner.rho
        self.texts = [partner.texts[k] for k in self.perm]
        self.ids = [partner.ids[k] for k in self.perm]

    def expected(self, s, j):
        """The state after shown action j without noise."""
        return self.partner.expected(s, self.perm[j])

    def step(self, s, j, z):
        """The state after shown action j with the noise z."""
        return self.partner.step(s, self.perm[j], z)


def demonstrations(effects, partner, index, k):
    """k positive demonstrations for one partner: in k start states that are never used by the episodes (episode
    numbers 100, 101, ...), the action that brings the partner closest to that state's goal according to the true
    effects, and its measured outcome. `partner` is a Partner or a PermutedPartner (action indices are the shown
    ones). Returns a list of (s, goal_index, action, s_next)."""
    V = effects["variables"]
    n = len(partner.texts)
    out = []
    for j in range(k):
        s, g, z = episode_setup(effects, index, 100 + j)
        goal = effects["goals"][g]
        a = int(np.argmin([goal_distance(partner.expected(s, b), goal, V) for b in range(n)]))
        out.append((s, g, a, partner.step(s, a, z[0])))
    return out

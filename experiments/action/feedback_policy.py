"""Refutation with less feedback: better / worse after every action, or only the final success (the state is estimated)."""
import numpy as np

from action_particles import ActionParticles, shortfall
from tied_refute import TiedRefutePolicy, tied_features, tied_log_prior
from world import goal_distance


class FeedbackPolicy(TiedRefutePolicy):
    """Player without access to post-action state; uses judgements and forecasts."""

    def __init__(self, *args, feedback="reaction", mean_effect=None, chance=0.0, learn=True, M=1000, **kwargs):
        super().__init__(*args, **kwargs)
        self.feedback = feedback
        self.mean_effect = mean_effect
        self.chance = chance
        self.learn = learn
        self.M = M
        self.particles = None
        self.trace = []
        self.open = False

    def new_partner(self):
        self.particles = []
        for j in range(self.K):
            log_prior = tied_log_prior(self.answers, j, self.ids, self.texts, self.variables, self.eps)
            mean = np.zeros(5) if self.mean_effect is None else self.mean_effect[j]
            self.particles.append(ActionParticles(log_prior, mean, M=self.M, sd=1.0,
                                                  seed=int(self.rng.integers(1e9))))
        self.cache = [None] * self.K
        self.trace = []
        self.open = False

    def start_episode(self, s, goal):
        if self.particles is None:
            self.new_partner()
        if self.open:
            self.learn_attempt(False, goal)
        self.state = np.array(s, float)
        self.start = np.array(s, float)
        self.memory = (-1, (), False)
        self.trace = []
        self.open = True
        self.drawn = [p.draw() for p in self.particles] if self.rng.random() < self.chance else None

    def model(self, j):
        if self.drawn is not None:
            h, e, b = self.drawn[j]
        else:
            if self.cache[j] is None:
                self.cache[j] = self.particles[j].best()
            h, e, b = self.cache[j]
        rule = self.rules_of(j, h)
        w = np.zeros((8, 5))
        w[0], w[6] = b, e
        g = (e < 0).astype(int)
        return rule, w, g

    def act(self, s, goal):
        models = [self.model(j) for j in range(self.K)]
        state = self.state
        beam = [(state, self.memory, None)]
        best = (np.inf, 0)
        for _ in range(self.depth):
            children = []
            for st, mem, first in beam:
                for j in range(self.K):
                    rule, w, g = models[j]
                    s2 = np.clip(st + self.change(st, j, mem, rule, w, g), 0, 10)
                    d = goal_distance(s2, goal, self.variables)
                    f = j if first is None else first
                    if d == 0:
                        return int(f)
                    children.append((d, f, s2, self.advance(mem, j, rule[0], rule[1])))
                    if d < best[0] - 1e-9:
                        best = (d, f)
            children.sort(key=lambda c: (c[0], c[1]))
            beam = [(s2, m2, f) for d, f, s2, m2 in children[:self.width]]
        return int(best[1])

    def observe(self, s, k, s_next, goal):
        variables = self.variables
        gain = goal_distance(s, goal, variables) - goal_distance(s_next, goal, variables)
        success = goal_distance(s_next, goal, variables) == 0
        reaction = 1 if gain > 0.5 else (-1 if gain < -0.5 else 0)
        R = tied_features(self.state, k, self.memory, self.K, self.grid,
                          self.needs_conds, self.fades_conds, self.recency,
                          self.fade_factor, self.F)[:, :, 6].astype(np.float32)
        if self.feedback == "reaction" and self.learn:
            self.particles[k].add((R[None], self.state.copy(),
                                   float(shortfall(self.state, goal, variables)), reaction),
                                  goal, variables)
            self.cache[k] = None
        rule, w, g = self.model(k)
        delta = self.change(self.state, k, self.memory, rule, w, g)
        self.trace.append((k, R, delta))
        self.state = np.clip(self.state + delta, 0, 10)
        self.memory = self.advance(self.memory, k, rule[0], rule[1])
        if success:
            self.learn_attempt(True, goal)
        elif shortfall(self.state, goal, variables) == 0:              # the attempt goes on, so the goal is not reached yet
            for v, op, thr in goal["conds"]:
                self.state[variables.index(v)] = thr - 0.5 if op == ">=" else thr + 0.5

    def learn_attempt(self, success, goal):
        self.open = False
        if not (self.feedback == "success" and self.learn and self.trace):
            return
        total = sum(delta for _, _, delta in self.trace)
        for k in set(k for k, _, _ in self.trace):
            steps = [(R, delta) for kk, R, delta in self.trace if kk == k]
            base = self.start + total - sum(delta for _, delta in steps)
            R = np.stack([r for r, _ in steps])
            self.particles[k].add((R, base, 0.0, bool(success)), goal, self.variables)
            self.cache[k] = None

"""
Task 2: watched policy (watch_policy.py): plans on a drawn world, watches other worlds for a safe path, and
plans on a verified world when the best one is unsafe. A world is a tuple (rules, ws, gs) as built at the
start of TiedRefutePolicy.act.
"""
import numpy as np
from tied_refute import TiedRefutePolicy
from world import goal_distance


class WatchedPolicy(TiedRefutePolicy):
    """Watches sampled worlds at the start of an episode and keeps one verified world when the plan is risky."""

    def __init__(self, *args, theta=0.0, n_worlds=30, n_tries=1, max_steps=16, max_errors=3, error_margin=0.5,
                 noise_sd=0.4, **kwargs):
        """Super with *args/**kwargs; watch parameters and a separate rng (seed + 77)."""
        super().__init__(*args, **kwargs)
        self.theta = theta
        self.n_worlds = n_worlds
        self.n_tries = n_tries
        self.max_steps = max_steps
        self.max_errors = max_errors
        self.error_margin = error_margin
        self.noise_sd = noise_sd
        self.watch_rng = np.random.default_rng(kwargs.get("seed", 0) + 77)
        self.watch_log = []
        self.world = None
        self.fresh = True

    def draw_world(self, tau, rng):
        """Build a world (rules, ws, gs) with belief randomness tau and the given rng; restore the old tau."""
        old = self.belief.tau
        self.belief.tau = tau
        try:
            K = self.K
            rules = [None] * K
            ws = [None] * K
            gs = [None] * K
            for j in range(K):
                h = self.belief.sample_index(j, rng)
                rules[j] = self.rules_of(j, h)
                ws[j], gs[j] = self.belief.sample_weights(j, h, rng)
            return rules, ws, gs
        finally:
            self.belief.tau = old

    def plan(self, s, memory, goal, world):
        """The beam search of TiedRefutePolicy.act on the given memory and world; returns the first action."""
        K = self.K
        rules, ws, gs = world
        beam = [(np.asarray(s, float), memory, None)]
        best = (np.inf, 0)
        for _ in range(self.depth):
            children = []
            for state, mem, first in beam:
                for j in range(K):
                    s2 = np.clip(state + self.change(state, j, mem, rules[j], ws[j], gs[j]), 0, 10)
                    d = goal_distance(s2, goal, self.variables)
                    f = j if first is None else first
                    if d == 0:
                        return int(f)
                    children.append((d, f, s2, self.advance(mem, j, rules[j][0], rules[j][1])))
                    if d < best[0] - 1e-9:
                        best = (d, f)
            children.sort(key=lambda c: (c[0], c[1]))
            beam = [(s2, m2, f) for d, f, s2, m2 in children[:self.width]]
        return int(best[1])

    def imagine(self, s, memory, goal, world):
        """Repeats plan inside the world without noise; returns (path, reached)."""
        s = np.asarray(s, float)
        path = []
        reached = False
        for _ in range(self.max_steps):
            j = self.plan(s, memory, goal, world)
            path.append(int(j))
            s = np.clip(s + self.change(s, j, memory, world[0][j], world[1][j], world[2][j]), 0, 10)
            memory = self.advance(memory, j, world[0][j][0], world[0][j][1])
            if goal_distance(s, goal, self.variables) == 0:
                reached = True
                break
        return path, reached

    def path_chance(self, path, s, memory, goal, worlds):
        """Share of worlds in which the fixed path from s reaches the goal (with noise and mistakes)."""
        s0 = np.asarray(s, float)
        count = 0
        for world in worlds:
            state = s0.copy()
            mem = memory
            errors = 0
            ok = False
            for j in path:
                d0 = goal_distance(state, goal, self.variables)
                state = np.clip(state + self.change(state, j, mem, world[0][j], world[1][j], world[2][j])
                                + self.noise_sd * self.watch_rng.standard_normal(5), 0, 10)
                mem = self.advance(mem, j, world[0][j][0], world[0][j][1])
                d = goal_distance(state, goal, self.variables)
                if d == 0:
                    ok = True
                    break
                if d - d0 > self.error_margin:
                    errors += 1
                    if errors == self.max_errors:
                        break
            if ok:
                count += 1
        return count / len(worlds)

    def start_episode(self, s, goal):
        """Super, then no world and a fresh episode."""
        super().start_episode(s, goal)
        self.world = None
        self.fresh = True

    def act(self, s, goal):
        """Watch once per episode; act on the kept world, otherwise like super."""
        if self.fresh:
            self.fresh = False
            self.watch(s, goal)
        if self.world is None:
            return super().act(s, goal)
        return self.plan(s, self.memory, goal, self.world)

    def watch(self, s, goal):
        """Imagine on a tau-0 world, judge the path on tau-1 worlds, keep a verified world when p < theta."""
        s = np.asarray(s, float)
        best = self.draw_world(0, self.watch_rng)
        path, reached = self.imagine(s, self.memory, goal, best)
        worlds = [self.draw_world(1.0, self.watch_rng) for _ in range(self.n_worlds)]
        p = self.path_chance(path, s, self.memory, goal, worlds)
        if p < self.theta:
            keep = None
            keep_len = None
            for w in worlds[:self.n_tries]:
                pth, r = self.imagine(s, self.memory, goal, w)
                if r and (keep_len is None or len(pth) < keep_len):
                    keep, keep_len = w, len(pth)
            self.world = keep if keep is not None else worlds[0]
        self.watch_log.append({"p": p, "path": path, "reached": reached, "changed": self.world is not None})
"""TiedRefutePolicy plus packet exploration: after stalled attempts it grows packets of actions one step at a time."""
import numpy as np

from packets import clues, find_packets, next_token
from tied_refute import TiedRefutePolicy, tied_pred
from world import goal_distance


class PacketPolicy(TiedRefutePolicy):
    """Normal planning, but repeated failures start an exploration mode that scores and tries action chains."""

    def __init__(self, *args, stall=2, max_explore=20, max_wrong=2, margin=0.5, gap=4, z_link=3.0, z_hint=1.2,
                 n_max=4, trust=0.97, useful=0.6, pair_prior=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.stall = stall
        self.max_explore = max_explore
        self.max_wrong = max_wrong
        self.margin = margin
        self.gap = gap
        self.z_link = z_link
        self.z_hint = z_hint
        self.n_max = n_max
        self.trust = trust
        self.useful = useful                                       # smallest extra effect worth a link
        self.L = None if pair_prior is None else pair_prior
        self.history = []
        self.packets = set()
        self.fails = 0
        self.started = False
        self.n_explore = 0
        self.exploring = False
        self.queue = []
        self.wrong = 0
        self.token = ()
        self.recent = []
        self.base = {}
        self.pairs = {}
        self.explore_log = []
        self.was_exploring = False
        self._cache = None

    def expected(self):
        """The believed effect of every action, shape (K, 5)."""
        return np.asarray(self.mean_effect, float)

    def pair_weight(self, p, b):
        """Weight of doing b after the actions p, boosted by any pair prior."""
        if self.L is None:
            return 1.0
        return 0.1 + self.L.get("%s>%s" % (self.ids[p[-1]], self.ids[b]), 0.0)

    def needs_first(self, b):
        """How likely b needs something done before it."""
        if b not in self.base:
            return 0.5
        v = self.base[b][0]
        n = np.linalg.norm(self.expected()[b])
        return 1.0 if v < 0.4 * n else 0.15

    def head(self, p):
        """How good the token p is as a preparation."""
        if len(p) >= 2:
            return 1.5
        if p[0] not in self.base:
            return 1.0
        v = self.base[p[0]][0]
        if v < -0.5:
            return 0.2
        return 1.0 if abs(v) <= 0.5 else 0.5

    def score(self, p, b, s, goal):
        """How promising it is to do b after the preparation p from state s toward goal."""
        if b in p or b in self.recent[:self.gap] or any(t[-1] == b for t in self.packets):
            return 0.0
        entry = self.pairs.get((p, b))
        if entry is not None:
            value, z, n = entry
            sd = value / z if z else 1.0
            if n >= self.n_max or value + sd < self.useful:         # tried enough, or surely adds nothing
                return 0.0
            hint = 5.0 if z >= self.z_hint else 0.7
        else:
            hint = 1.0
        if self._cache is not None:
            gain = self._cache[b]
        else:
            d0 = goal_distance(s, goal, self.variables)
            d1 = goal_distance(np.clip(s + self.expected()[b], 0, 10), goal, self.variables)
            gain = max(0.0, d0 - d1)
        steps = 1 if p == self.token else len(p) + 1
        return hint * self.pair_weight(p, b) * self.needs_first(b) * self.head(p) * (0.2 + gain) / steps

    def pick(self, s, goal):
        """The best (token, action) pair to try, computing the per-action gains once."""
        E = self.expected()
        d0 = goal_distance(s, goal, self.variables)
        self._cache = {b: max(0.0, d0 - goal_distance(np.clip(s + E[b], 0, 10), goal, self.variables))
                       for b in range(self.K)}
        tokens = [(a,) for a in range(self.K)] + sorted(self.packets)
        best = None
        best_score = 0.0
        for p in tokens:
            for b in range(self.K):
                sc = self.score(p, b, s, goal)
                if sc > best_score:
                    best_score = sc
                    best = (p, b)
        self._cache = None
        return best

    def start_episode(self, s, goal):
        """Count a failure, reset the episode, and start or continue exploration."""
        if self.started:
            self.fails += 1
        self.started = True
        super().start_episode(s, goal)
        self.queue = []
        self.wrong = 0
        self.token = ()
        self.recent = []
        self.history.append([])
        if len(self.history) > 1 and self.was_exploring:
            self.learn()
        if self.packets:
            self.believe()
        self.exploring = self.fails >= self.stall and self.n_explore < self.max_explore
        if self.exploring:
            self.n_explore += 1
            self.base, self.pairs = clues(self.history, self.packets, self.K, self.expected())
        self.was_exploring = self.exploring

    def learn(self):
        """Grow the packet set from the recorded attempts."""
        new = find_packets(self.history, self.packets, self.K, self.expected(), self.z_link)
        if new != self.packets:
            self.explore_log.append({"attempt": len(self.history) - 1, "new": sorted(new - self.packets)})
            self.packets = new
            self.fails = 0

    def believe(self):
        """Raise the belief in the linked hypotheses of the known packets."""
        for t in self.packets:
            b = t[-1]
            a = t[-2]
            level = 2 if len(t) == 2 else 3
            x = None
            for l in range(1, 2 * self.K - 1):
                if tied_pred(self.K, b, l) == (a, level):
                    x = l
                    break
            mask = self.li == x
            q = float(self.belief.posterior(b)[mask].sum())
            q = min(max(q, 1e-12), 1 - 1e-12)
            if q < self.trust:
                delta = np.log(self.trust / (1 - self.trust)) - np.log(q / (1 - q))
                self.belief.logpriors[b][mask] += delta
                self.belief.score[b][mask] += delta

    def act(self, s, goal):
        """Follow the explored queue when exploring, else plan normally."""
        if self.exploring and self.wrong < self.max_wrong:
            if not self.queue:
                best = self.pick(s, goal)
                if best is None:
                    self.exploring = False
                else:
                    p, b = best
                    self.queue = [b] if p == self.token else list(p) + [b]
            if self.queue:
                return int(self.queue.pop(0))
        return super().act(s, goal)

    def observe(self, s, k, s_next, goal):
        """Update the belief, then track the token, recent actions and wrong steps."""
        super().observe(s, k, s_next, goal)
        y = np.asarray(s_next, float) - np.asarray(s, float)
        self.history[-1].append((np.asarray(s, float).copy(), int(k), y))
        self.token = next_token(self.token, k, self.packets)
        self.recent.insert(0, k)
        if self.exploring:
            self.base, self.pairs = clues(self.history, self.packets, self.K, self.expected())
        d0 = goal_distance(s, goal, self.variables)
        d1 = goal_distance(s_next, goal, self.variables)
        if d1 - d0 > self.margin:
            self.wrong += 1
            if self.wrong >= self.max_wrong:
                self.queue = []
        if d1 == 0:
            self.fails = -1
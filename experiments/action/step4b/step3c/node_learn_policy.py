"""NodeLearnPolicy: learned effects using the same in-order rule as the nodes."""
import numpy as np
from antibandit import holds
from conditions import ages, in_order
from node_plan_policy import NodePlanPolicy
from tied_refute import pred_options


def node_features(s, j, memory, ok, K, grid, needs_conds, fades_conds, recency, fade_factor, F):
    """As tied_features but the order is given by ok (bool) instead of the predecessor memory."""
    li, ni, fi = grid
    L = 2 * K - 1
    idx = np.arange(L)
    level = np.where(idx == 0, 1, np.where(idx < K, 2, 3))
    options = np.asarray(pred_options(K, j))
    pred = np.full(L, -1, dtype=int)
    second = (idx >= 1) & (idx <= K - 1)
    third = (idx >= K) & (idx <= 2 * K - 2)
    pred[second] = options[idx[second]]
    pred[third] = options[idx[third] - K + 1]
    cat_l = np.where(ok, 0, np.where(level == 3, 2, 1))
    max_n = int(ni.max()) + 1
    max_f = int(fi.max()) + 1
    need_viol = np.zeros(max_n, dtype=bool)
    for n in range(1, max_n):
        need_viol[n] = not holds(s, needs_conds[n - 1])
    fades_ok = np.zeros(max_f, dtype=bool)
    for f in range(1, max_f):
        fades_ok[f] = holds(s, fades_conds[f - 1])
    cat = np.where(need_viol[ni], 3, cat_l[li])
    ff = np.where((cat != 3) & (fi > 0) & fades_ok[fi], fade_factor, 1.0)
    m = recency[memory[1].index(j)] if j in memory[1] else 1.0
    annoy = 1.0 if memory[1][:1] == (j,) else 0.0
    r0 = F[cat, 0] * ff * m
    r1 = F[cat, 1] * ff * m
    H = li.shape[0]
    X = np.zeros((H, 2, 8), dtype=float)
    X[:, :, 0] = 1.0
    X[:, :, 1:6] = (s - 5) / 5
    X[:, 0, 6] = r0
    X[:, 1, 6] = r1
    X[:, :, 7] = annoy
    return X


class NodeLearnPolicy(NodePlanPolicy):
    """NodePlanPolicy with a learned belief that uses the node in-order rule for all hypotheses."""

    def __init__(self, *args, avoid_noop=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.avoid_noop = avoid_noop
        self.noop = set()               # actions that left the state unchanged since the last change
        self.noop_avoided = 0           # how many times an action was replaced
        self.noop_rng = np.random.default_rng(kwargs.get("seed", 0) + 3)

    def features(self, s, k):
        """Features of every hypothesis of k: in-order from the learned need when k is in self.need."""
        if k in self.need:
            ok = in_order(k, ages(self.done), self.need, self.dur)
            return node_features(s, k, self.memory, ok, self.K, self.grid,
                                 self.needs_conds, self.fades_conds, self.recency, self.fade_factor, self.F)
        return super().features(s, k)

    def replay(self):
        """Recompute the belief from the prior over every recorded attempt using the current self.need."""
        self.new_partner()
        for attempt in self.history:
            self.memory = (-1, (), False)
            self.done = ()
            for s, k, y in attempt:
                ok = in_order(k, ages(self.done), self.need, self.dur)
                X = self.features(s, k)
                self.belief.observe(k, X, y)
                pred, level, _, _ = self.rules_of(k, self.belief.map_index(k))
                self.memory = self.advance(self.memory, k, pred, level)
                self.done = (((k, ok),) + self.done)[:4]
        self.memory = (-1, (), False)
        self.done = ()

    def act(self, s, goal):
        """Plan as usual but avoid repeating an action that left the state unchanged."""
        a = int(super().act(s, goal))
        if self.avoid_noop and a in self.noop:
            others = [j for j in range(self.K) if j not in self.noop]
            if others:
                a = int(self.noop_rng.choice(others))
                self.nqueue = []
                self.noop_avoided += 1
        return a

    def observe(self, s, k, s_next, goal):
        """Update as usual and remember actions that left the state unchanged."""
        super().observe(s, k, s_next, goal)
        if self.avoid_noop:
            if np.allclose(np.asarray(s, float), np.asarray(s_next, float), atol=1e-9):
                self.noop.add(int(k))
            else:
                self.noop = set()

    def start_episode(self, s, goal):
        """Reset the episode, learn from previous attempts, replay and raise links if the need changed."""
        old = {k: list(v) for k, v in self.need.items()}
        old_dur = dict(self.dur)
        super().start_episode(s, goal)
        if self.need != old or self.dur != old_dur:
            self.replay()
            self.believe()
            self.raise_links()
        self.memory = (-1, (), False)
        self.done = ()
        if not getattr(self, "probing", False):                     # keep a waiting trial queued by NodePolicy
            self.nqueue = []
        self.noop = set()
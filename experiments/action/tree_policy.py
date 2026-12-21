import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from world import goal_distance


class TreePlanPolicy:
    """docstring"""
    def __init__(self, name, variables, K, mean_effect=None, depth=3, width=20, n_recent=4, n_trees=30, seed=0):
        self.name = name
        self.variables = variables
        self.K = K
        self.depth = depth
        self.width = width
        self.n_recent = n_recent
        self.n_trees = n_trees
        self.seed = seed
        self.prior = np.zeros((K, 5)) if mean_effect is None else np.asarray(mean_effect, float)
        self.rng = np.random.default_rng(seed)
        self.X = []
        self.Y = []
        self.model = None
        self.memory = ()

    def new_partner(self):
        self.X = []
        self.Y = []
        self.model = None
        self.memory = ()

    def start_episode(self, s, goal):
        self.memory = ()

    def features(self, s, j, memory):
        s = np.asarray(s, float) / 10
        feats = np.zeros(5 + self.K + 2 * (self.K + 1) + 1, dtype=float)
        feats[:5] = s
        feats[5 + j] = 1.0
        base = 5 + self.K
        mem0 = memory[0] if len(memory) >= 1 else None
        if mem0 is None:
            feats[base + self.K] = 1.0
        else:
            feats[base + mem0] = 1.0
        base2 = base + self.K + 1
        mem1 = memory[1] if len(memory) >= 2 else None
        if mem1 is None:
            feats[base2 + self.K] = 1.0
        else:
            feats[base2 + mem1] = 1.0
        feats[-1] = sum(1 for a in memory if a == j)
        return feats

    def forecast(self, X, js):
        js = np.asarray(js)
        out = self.prior[js].copy()
        if self.model is not None:
            out = out + self.model.predict(np.array(X))
        return out

    def act(self, s, goal):
        beam = [(np.asarray(s, float), self.memory, None)]
        best = (np.inf, 0)
        for _ in range(self.depth):
            rows = [(state, mem, first, j) for state, mem, first in beam for j in range(self.K)]
            D = self.forecast(np.array([self.features(st, j, m) for st, m, f, j in rows]),
                              np.array([r[3] for r in rows]))
            children = []
            for (state, mem, first, j), dl in zip(rows, D):
                s2 = np.clip(state + dl, 0, 10)
                d = goal_distance(s2, goal, self.variables)
                f = j if first is None else first
                if d == 0:
                    return int(f)
                children.append((d, f, s2, ((j,) + mem)[:self.n_recent]))
                if d < best[0] - 1e-9:
                    best = (d, f)
            children.sort(key=lambda c: (c[0], c[1]))
            beam = [(s2, m2, f) for d, f, s2, m2 in children[:self.width]]
        return int(best[1])

    def observe(self, s, k, s_next, goal):
        x = self.features(s, k, self.memory)
        self.X.append(x)
        self.Y.append(np.asarray(s_next, float) - np.asarray(s, float) - self.prior[k])
        self.memory = ((k,) + self.memory)[:self.n_recent]
        if len(self.X) >= 5:
            self.model = ExtraTreesRegressor(
                n_estimators=self.n_trees,
                min_samples_leaf=2,
                random_state=int(self.rng.integers(1e9)),
                n_jobs=1
            ).fit(np.array(self.X), np.array(self.Y))

import numpy as np
from world import goal_distance

class ChronosGreedyPolicy:
    """Chronos-2 greedy policy: forecast next state per action and pick the best."""
    def __init__(self, name, variables, K, pipeline, history=100, seed=0):
        self.name = name
        self.variables = variables
        self.K = K
        self.pipeline = pipeline
        self.history = history
        self.rng = np.random.default_rng(seed)
        self.labels = np.array([f"a{j}" for j in range(K)])
        self.states = []
        self.acts = []

    def new_partner(self):
        self.states = []
        self.acts = []

    def start_episode(self, s, goal):
        self.states.append(np.asarray(s, float))
        self.acts.append("start")

    def act(self, s, goal):
        if len(self.states) < 3:
            return int(self.rng.integers(self.K))
        T = np.array(self.states[-self.history:]).T
        A = np.array(self.acts[-self.history:])
        inputs = [
            {
                "target": T,
                "past_covariates": {"action": A},
                "future_covariates": {"action": self.labels[j:j + 1]},
            }
            for j in range(self.K)
        ]
        out = self.pipeline.predict(inputs, prediction_length=1)
        dists = []
        for j in range(self.K):
            o = out[j]
            if hasattr(o, "numpy"):
                o = o.numpy()
            pred_j = np.clip(np.asarray(o)[:, 10, 0], 0, 10)
            dists.append(goal_distance(pred_j, goal, self.variables))
        return int(np.argmin(dists))

    def observe(self, s, k, s_next, goal):
        self.states.append(np.asarray(s_next, float))
        self.acts.append(self.labels[k])

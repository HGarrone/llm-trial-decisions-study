"""
Policies for the chain world that plan a few steps ahead. ForecastPlanPolicy learns the effects of the actions
from its own trials (one Bayesian linear regression per action) and, at every step, imagines the next steps with one
Thompson sample of its model and takes the first action of the best sequence. Its features are generic (state,
previous action, how recently the action was used) or "told" (the form of the rules, not their effects).
OraclePlanPolicy plans with the true rules (upper bound).
"""
import copy

import numpy as np

from antibandit import holds, plan_action
from world import goal_distance

N_GAPS = 4


class BayesLinearPerAction:
    """One Bayesian linear regression per action of the change of the state (5 numbers) on a feature vector x of
    length F: delta = x @ W[k], prior W[k] ~ N(M0[k], sd_prior^2 I) column by column, known noise sd_noise."""
    tau = 1.0                                                          # randomness of the samples (1: Thompson, 0: none)

    def __init__(self, n_actions, n_features, sd_prior=1.5, sd_noise=0.6, prior_mean=None):
        """Prior mean `prior_mean` (K x F x 5) or zeros."""
        self.n_actions = n_actions
        self.n_features = n_features
        self.sd_prior = sd_prior
        self.sd_noise = sd_noise
        self.Lam = [np.eye(n_features) / sd_prior**2 for _ in range(n_actions)]
        self.b = [np.zeros((n_features, 5)) for _ in range(n_actions)]
        self.M_cache = [None] * n_actions
        self.cov_cache = [None] * n_actions
        self.L_cache = [None] * n_actions
        if prior_mean is not None:
            for k in range(n_actions):
                self.b[k] = self.Lam[k] @ prior_mean[k]

    def observe(self, k, x, delta):
        """Add one trial of action k with features x and change delta."""
        self.Lam[k] += np.outer(x, x) / self.sd_noise**2
        self.b[k] += np.outer(x, delta) / self.sd_noise**2
        self.M_cache[k] = None
        self.cov_cache[k] = None
        self.L_cache[k] = None

    def _compute_posterior(self, k):
        """Posterior mean and Cholesky factor of action k (cached)."""
        if self.M_cache[k] is not None:
            return self.M_cache[k], self.L_cache[k]

        cov = np.linalg.inv(self.Lam[k])
        cov = (cov + cov.T) / 2
        M = cov @ self.b[k]
        L = np.linalg.cholesky(cov + 1e-10 * np.eye(len(cov)))
        self.M_cache[k] = M
        self.L_cache[k] = L
        return M, L

    def mean(self, k, x) -> np.ndarray:
        """Posterior mean of the change for action k and features x."""
        M, _ = self._compute_posterior(k)
        return x @ M

    def sample(self, rng) -> list:
        """One Thompson sample of every W[k]."""
        samples = []
        for k in range(self.n_actions):
            M, L = self._compute_posterior(k)
            samples.append(M + self.tau * (L @ rng.standard_normal((self.n_features, 5))))
        return samples


class RuleInfo:
    """What the "told" forecaster knows about the rules (not their effects): for every shown action, its chain and
    position, its needs / fades conditions, the recency factors and the fading factor."""

    def __init__(self, effects, ids, variables):
        """effects: the chain-world table; ids: action ids in the shown order; variables: the 5 variable names."""
        self.position, self.needs, self.fades = {}, {}, {}
        self.rules = dict(effects["rules"])
        self.n_recent = len(effects["rules"]["recency"])
        self.recency = list(effects["rules"]["recency"])
        self.fade_factor = effects["rules"]["fade_factor"]
        self.annoy = True
        for c, chain in enumerate(effects["chains"]):
            for p, aid in enumerate(chain, 1):
                self.position[ids.index(aid)] = (c, p)
        for action in effects["actions"]:
            j = ids.index(action["id"])
            for key, table in (("needs", self.needs), ("fades", self.fades)):
                if key in action:
                    name, op, th = action[key]
                    table[j] = (variables.index(name), op, th)

    def without(self, part):
        """Return a copy of this RuleInfo with one piece of knowledge removed (never mutates self)."""
        new = copy.copy(self)
        new.position = dict(self.position)
        new.needs = dict(self.needs)
        new.fades = dict(self.fades)
        new.recency = list(self.recency)
        if part == "chains":
            new.position = {}
        elif part == "context":
            new.needs = {}
            new.fades = {}
        elif part == "recency":
            new.recency = [1.0] * self.n_recent
            new.annoy = False
        else:
            raise ValueError(f"unknown part {part!r}")
        return new


def chain_step_ok(j, memory, info):
    """True when shown action j is an A2 or A3 done right after the previous step of its chain, correctly done."""
    if j not in info.position:
        return False
    c, p = info.position[j]
    return p > 1 and memory[2] and info.position.get(memory[0]) == (c, p - 1)


def advance(memory, j, info=None, n_recent=N_GAPS):
    """The memory a policy keeps of its own past after it takes shown action j: (j, recent actions, prepared)."""
    recent = ((j,) + memory[1])[:n_recent]
    if info is None or j not in info.position:
        return (j, recent, False)
    p = info.position[j][1]
    prepared = p == 1 or (p == 2 and chain_step_ok(j, memory, info))
    return (j, recent, prepared)


def generic_features(s, j, memory, n_actions):
    """[1, (s - 5) / 5, one-hot previous action, one-hot of how many steps ago j was used]."""
    s = np.asarray(s, dtype=np.float64)
    prev_action, recent_tuple, _ = memory
    features = [1.0]
    features.extend((s - 5) / 5)

    # Previous action one-hot
    prev_onehot = [0.0] * n_actions
    if prev_action != -1:
        prev_onehot[prev_action] = 1.0
    features.extend(prev_onehot)

    # Gap one-hot
    gap_onehot = [0.0] * N_GAPS
    try:
        idx = recent_tuple.index(j)
        gap_onehot[idx] = 1.0
    except ValueError:
        pass
    features.extend(gap_onehot)

    return np.array(features)


def told_features(s, j, memory, info):
    """Features in the form of the rules: [1, (s - 5) / 5] (drift), then m * f * one-hot of the effect category
    (normal or correct chain step / chain step out of order / need not met), with m the recency factor and f the
    fading factor, then 1 if j repeats the previous action at once (annoyance). Linear in the unknown effects."""
    s = np.asarray(s, dtype=np.float64)
    if j in info.needs and not holds(s, info.needs[j]):
        cat = 2
    elif j in info.position and info.position[j][1] > 1 and not chain_step_ok(j, memory, info):
        cat = 1
    else:
        cat = 0
    f = info.fade_factor if cat != 2 and j in info.fades and holds(s, info.fades[j]) else 1.0
    m = info.recency[memory[1].index(j)] if j in memory[1] else 1.0
    effect = np.zeros(3)
    effect[cat] = m * f
    annoy = 1.0 if info.annoy and memory[1][:1] == (j,) else 0.0
    return np.concatenate([[1.0], (s - 5.0) / 5.0, effect, [annoy]])


def learnb_features(s, j, memory, info):
    """Features for the "learn the recency / fade / annoy" forecaster: drift block, then a one-hot over
    (effect category x recency gap x fading), learned rather than known."""
    s = np.asarray(s, dtype=np.float64)
    if j in info.needs and not holds(s, info.needs[j]):
        cat = 2
    elif j in info.position and info.position[j][1] > 1 and not chain_step_ok(j, memory, info):
        cat = 1
    else:
        cat = 0
    fade = 1 if (cat != 2 and j in info.fades and holds(s, info.fades[j])) else 0
    gap = 0 if j not in memory[1] else memory[1].index(j) + 1
    n_gaps = info.n_recent + 1
    onehot = np.zeros(3 * n_gaps * 2)
    onehot[(cat * n_gaps + gap) * 2 + fade] = 1.0
    return np.concatenate([[1.0], (s - 5.0) / 5.0, onehot])


def rule_info_from_guess(guess, effects, ids, variables):
    """Build the RuleInfo for a guessed action-specific rule table, without mutating the true effects."""
    the_copy = copy.deepcopy(effects)
    the_copy["chains"] = guess["chains"]
    for action in the_copy["actions"]:
        action.pop("needs", None)
        action.pop("fades", None)
        if action["id"] in guess["needs"]:
            action["needs"] = list(guess["needs"][action["id"]])
        if action["id"] in guess["fades"]:
            action["fades"] = list(guess["fades"][action["id"]])
    return RuleInfo(the_copy, ids, variables)


class ForecastPlanPolicy:
    """Learns the effects from its own trials and plans `depth` steps ahead on one Thompson sample of its model."""

    def __init__(self, name, n_actions, variables, features, info=None, depth=3, width=8, seed=0,
                 conjecturer=None):
        """features(s, j, memory) -> x; info: RuleInfo or None; conjecturer(s) -> (M0, ms) or None."""
        self.name = name
        self.n_actions = n_actions
        self.variables = variables
        self.features = features
        self.info = info
        self.n_recent = info.n_recent if info is not None else N_GAPS
        self.depth = depth
        self.width = width
        self.rng = np.random.default_rng(seed)
        self.conjecturer = conjecturer
        self.model = None
        self.memory = (-1, (), False)
        self.conj_ms = []

    def new_partner(self):
        """Forget the previous partner."""
        self.model = None

    def start_episode(self, s, goal):
        """Build the model at the first episode with a partner; reset the memory of the episode."""
        if self.model is None:
            F = len(self.features(s, 0, (-1, (), False)))
            prior_mean = None
            if self.conjecturer is not None:
                M0, ms = self.conjecturer(s)
                M0 = np.asarray(M0, dtype=np.float64)
                prior_mean = np.zeros((self.n_actions, F, 5))
                for k in range(self.n_actions):
                    prior_mean[k, 0, :] = M0[k * 6]
                self.conj_ms.append(ms)
            self.model = BayesLinearPerAction(self.n_actions, F, prior_mean=prior_mean)
        self.memory = (-1, (), False)

    def act(self, s, goal):
        """First action of the best sequence on one Thompson sample of the model (beam search)."""
        W = self.model.sample(self.rng)
        beam = [(np.asarray(s, dtype=np.float64), self.memory, None)]
        best = (float("inf"), 0)
        for _ in range(self.depth):
            children = []
            for state, mem, first in beam:
                for j in range(self.n_actions):
                    s2 = np.clip(state + self.features(state, j, mem) @ W[j], 0.0, 10.0)
                    d = goal_distance(s2, goal, self.variables)
                    f = j if first is None else first
                    if d == 0:
                        return int(f)
                    children.append((d, f, s2, advance(mem, j, self.info, self.n_recent)))
                    if d < best[0] - 1e-9:
                        best = (d, f)
            children.sort(key=lambda c: (c[0], c[1]))
            beam = [(s2, m2, f) for d, f, s2, m2 in children[:self.width]]
        return int(best[1])

    def observe(self, s, k, s_next, goal):
        """Learn from the trial and update the memory of the episode."""
        x = self.features(s, k, self.memory)
        self.model.observe(k, x, np.asarray(s_next, dtype=np.float64) - np.asarray(s, dtype=np.float64))
        self.memory = advance(self.memory, k, self.info, self.n_recent)


class OraclePlanPolicy:
    """Plans with the true rules of the current partner (set `partner` before each partner): the upper bound."""

    def __init__(self, variables, depth=6, width=10):
        """depth and width of the beam search."""
        self.name = "oracle-plan"
        self.variables = variables
        self.depth = depth
        self.width = width
        self.partner = None

    def new_partner(self):
        """Nothing to forget."""

    def start_episode(self, s, goal):
        """Nothing to prepare."""

    def act(self, s, goal):
        """The planner's action on the partner's true rules and memory."""
        return plan_action(self.partner, s, self.partner.memory, goal, self.variables, self.depth, self.width)

    def observe(self, s, k, s_next, goal):
        """Nothing to learn."""

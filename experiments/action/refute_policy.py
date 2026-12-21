"""
Conjecture and refutation for the chain world: every hypothesis about the action-specific rules of each action
(predecessor, needs, fades) keeps its own Bayesian linear regression; hypotheses are weighed by prior (the LLM's
answers mixed with uniform, or uniform) times the sequential marginal likelihood of the observed trials.
"""
import numpy as np

from antibandit import holds
from world import goal_distance
from rule_conjecture import NONE_PRED, NEVER_BACKFIRES, ALWAYS_FULL, condition_options

LOW, HIGH = 4.0, 6.0


def condition_lists(n_vars=5):
    """Return (needs_conds, fades_conds): each 10 (vi, op, th) tuples in condition_options order."""
    needs, fades = [], []
    for vi in range(n_vars):
        # low: backfires when variable is low -> (vi, ">=", LOW)
        needs.append((vi, ">=", LOW))
        # high: backfires when variable is high -> (vi, "<=", HIGH)
        needs.append((vi, "<=", HIGH))
        # low: little effect when already low -> (vi, "<=", LOW)
        fades.append((vi, "<=", LOW))
        # high: little effect when high -> (vi, ">=", HIGH)
        fades.append((vi, ">=", HIGH))
    return needs, fades


def pred_options(K, j):
    """Action-predecessor options for action j: [-1] plus all k != j, in shown order."""
    return [-1] + [k for k in range(K) if k != j]


def hypothesis_grid(K, n_conds=10):
    """Grid arrays (pi, ni, fi), pi-major then ni then fi; length K * (n_conds + 1) ** 2."""
    M = n_conds + 1
    pi = np.repeat(np.arange(K), M * M)
    ni = np.tile(np.repeat(np.arange(M), M), K)
    fi = np.tile(np.arange(M), K * M)
    return pi, ni, fi


def log_prior(answers, j, ids, texts, variables, eps=0.2):
    """Log prior of the H hypotheses of action j."""
    K = len(ids) if ids is not None else 17
    n_conds = len(condition_options(variables)) if variables is not None else 10
    H = K * (n_conds + 1) ** 2
    pi, ni, fi = hypothesis_grid(K, n_conds)
    if answers is None:
        return np.zeros(H)

    id_j = ids[j]
    pred_ans = answers.get(f"pred|{id_j}", {})
    needs_ans = answers.get(f"needs|{id_j}", {})
    fades_ans = answers.get(f"fades|{id_j}", {})

    opts = pred_options(K, j)
    cond_texts = condition_options(variables)

    Pp = np.zeros(K)
    Pp[0] = pred_ans.get(NONE_PRED, 0.0)
    for p in range(1, K):
        Pp[p] = pred_ans.get(texts[opts[p]], 0.0)

    Pn = np.zeros(n_conds + 1)
    Pn[0] = needs_ans.get(NEVER_BACKFIRES, 0.0)
    for c in range(n_conds):
        Pn[c + 1] = needs_ans.get(cond_texts[c], 0.0)

    Pf = np.zeros(n_conds + 1)
    Pf[0] = fades_ans.get(ALWAYS_FULL, 0.0)
    for c in range(n_conds):
        Pf[c + 1] = fades_ans.get(cond_texts[c], 0.0)

    def mix(P):
        s = P.sum()
        P = P / s if s > 0 else np.full(len(P), 1.0 / len(P))
        return (1.0 - eps) * P + eps / len(P)

    Pp, Pn, Pf = mix(Pp), mix(Pn), mix(Pf)
    return np.log(Pp[pi]) + np.log(Pn[ni]) + np.log(Pf[fi])


def hypothesis_features(s, j, memory, K, grid, needs_conds, fades_conds, recency, fade_factor):
    """Feature matrix X (H, 10) for action j's hypotheses under state s and memory."""
    pi, ni, fi = grid
    H = len(pi)

    needs_viol = np.zeros(len(needs_conds) + 1, dtype=bool)
    for c in range(len(needs_conds)):
        needs_viol[c + 1] = not holds(s, needs_conds[c])
    fade_on = np.zeros(len(fades_conds) + 1, dtype=bool)
    for c in range(len(fades_conds)):
        fade_on[c + 1] = holds(s, fades_conds[c])

    opts = pred_options(K, j)
    chain_bad = np.zeros(K, dtype=bool)
    for p in range(1, K):
        chain_bad[p] = not (memory[0] == opts[p] and memory[2])

    sel_needs = needs_viol[ni]
    sel_chain = chain_bad[pi]
    cat = np.where(sel_needs, 2, np.where(sel_chain, 1, 0)).astype(int)

    sel_fade = fade_on[fi] & (fi > 0)
    ff = np.where((cat != 2) & sel_fade, fade_factor, 1.0)

    recent = memory[1]
    m = recency[recent.index(j)] if j in recent else 1.0
    annoy = 1.0 if recent[:1] == (j,) else 0.0

    eff = m * ff
    e0 = np.where(cat == 0, eff, 0.0)
    e1 = np.where(cat == 1, eff, 0.0)
    e2 = np.where(cat == 2, eff, 0.0)
    annoy_col = np.full(H, annoy)

    s5 = np.asarray(s, dtype=float)
    state = np.tile((s5 - 5.0) / 5.0, (H, 1))
    ones = np.ones((H, 1))
    return np.hstack([ones, state, e0[:, None], e1[:, None], e2[:, None], annoy_col[:, None]])


class StructureBelief:
    """Per action: H Bayesian linear regressions delta = x @ W (W: 10 x 5, prior N(0, sd_prior^2 I) per column,
    noise sd_noise), their accumulated log evidence (sequential marginal likelihood) and the log prior."""

    def __init__(self, K, logpriors, sd_prior=1.5, sd_noise=0.6):
        self.sd_noise = float(sd_noise)
        self.logpriors = [np.asarray(lp, dtype=float) for lp in logpriors]
        self.K = len(self.logpriors)
        self.H = self.logpriors[0].shape[0]
        eye = np.eye(10)
        self.Sigma = [np.broadcast_to((sd_prior ** 2) * eye, (self.H, 10, 10)).copy() for _ in range(self.K)]
        self.b = [np.zeros((self.H, 10, 5), dtype=float) for _ in range(self.K)]
        self.logev = [np.zeros(self.H, dtype=float) for _ in range(self.K)]

    def observe(self, j, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(5)
        Sigma = self.Sigma[j]
        b = self.b[j]
        Sx = np.einsum('hqp,hp->hq', Sigma, X)
        q = np.einsum('hp,hp->h', X, Sx)
        mean = np.einsum('hf,hfd->hd', Sx, b)
        var = self.sd_noise ** 2 + q
        diff = y[None, :] - mean
        inc = np.sum(-0.5 * np.log(2 * np.pi * var)[:, None] - (diff ** 2) / (2 * var[:, None]), axis=1)
        self.logev[j] += inc
        Sigma -= np.einsum('hp,hq->hpq', Sx, Sx) / var[:, None, None]
        b += np.einsum('hp,d->hpd', X, y) / (self.sd_noise ** 2)

    def posterior(self, j):
        scores = self.logpriors[j] + self.logev[j]
        scores = scores - scores.max()
        p = np.exp(scores)
        return p / p.sum()

    def map_index(self, j):
        return int(np.argmax(self.logpriors[j] + self.logev[j]))

    def sample_index(self, j, rng):
        return int(rng.choice(self.H, p=self.posterior(j)))

    def sample_weights(self, j, h, rng):
        Sigma_h = (self.Sigma[j][h] + self.Sigma[j][h].T) / 2
        b_h = self.b[j][h]
        M = Sigma_h @ b_h
        L = np.linalg.cholesky(Sigma_h + 1e-10 * np.eye(10))
        return M + L @ rng.standard_normal((10, 5))

    def mean_weights(self, j, h):
        return self.Sigma[j][h] @ self.b[j][h]


def structure_features(s, j, memory, pred_j, n_j, f_j, needs_conds, fades_conds, recency, fade_factor):
    """The (10,) feature vector of action j under one hypothesis (pred_j, n_j, f_j): one row of hypothesis_features."""
    if n_j > 0 and not holds(s, needs_conds[n_j - 1]):
        cat = 2
    elif pred_j != -1 and not (memory[0] == pred_j and memory[2]):
        cat = 1
    else:
        cat = 0
    if cat != 2 and f_j > 0 and holds(s, fades_conds[f_j - 1]):
        ff = fade_factor
    else:
        ff = 1.0
    recent = memory[1]
    m = recency[recent.index(j)] if j in recent else 1.0
    annoy = 1.0 if recent[:1] == (j,) else 0.0
    oh = np.zeros(3)
    oh[cat] = 1.0
    return np.concatenate([
        [1.0],
        (np.asarray(s, float) - 5.0) / 5.0,
        oh * m * ff,
        [annoy],
    ])

def advance_structure(memory, j, pred, n_recent):
    """The memory after action j under a structure (pred[k] = predecessor of k or -1): the flag says j was done in
    order. Whether j has a follower is left to the hypothesis of the next action (asking the current best structure
    here would deny a true but not yet believed link its evidence)."""
    recent = ((j,) + memory[1])[:n_recent]
    ok = pred[j] == -1 or (memory[0] == pred[j] and memory[2])
    return (j, recent, bool(ok))

class RefutePlanPolicy:
    """Conjecture and refutation: keep every structure hypothesis per action, weigh by prior x evidence, and
    plan on one sampled structure and one sampled set of effects (Thompson sampling on both)."""
    def __init__(self, name, n_actions, variables, ids, texts, recency, fade_factor, answers=None, eps=0.2,
                 depth=3, width=8, seed=0):
        self.name = name
        self.K = n_actions
        self.variables = variables
        self.ids = ids
        self.texts = texts
        self.recency = recency
        self.fade_factor = fade_factor
        self.answers = answers
        self.eps = eps
        self.depth = depth
        self.width = width
        self.rng = np.random.default_rng(seed)
        self.grid = hypothesis_grid(n_actions)
        self.pi, self.ni, self.fi = self.grid
        self.needs_conds, self.fades_conds = condition_lists(len(variables))
        self.belief = None
        self.memory = (-1, (), False)

    def new_partner(self):
        K = self.K
        self.belief = StructureBelief(
            K,
            [log_prior(self.answers, j, self.ids, self.texts, self.variables, self.eps) for j in range(K)],
        )

    def start_episode(self, s, goal):
        if self.belief is None:
            self.new_partner()
        self.memory = (-1, (), False)

    def structure(self, sample):
        K = self.K
        pi, ni, fi = self.grid
        hs = []
        pred = [0] * K
        needs = [0] * K
        fades = [0] * K
        for j in range(K):
            h = self.belief.sample_index(j, self.rng) if sample else self.belief.map_index(j)
            hs.append(h)
            pred[j] = pred_options(K, j)[pi[h]]
            needs[j] = ni[h]
            fades[j] = fi[h]
        return hs, pred, needs, fades

    def act(self, s, goal):
        K = self.K
        recency = self.recency
        fade_factor = self.fade_factor
        hs, pred, needs, fades = self.structure(True)
        W = [self.belief.sample_weights(j, hs[j], self.rng) for j in range(K)]
        beam = [(np.asarray(s, float), self.memory, None)]
        best = (np.inf, 0)
        for _ in range(self.depth):
            children = []
            for state, mem, first in beam:
                for j in range(K):
                    x = structure_features(state, j, mem, pred[j], needs[j], fades[j],
                                            self.needs_conds, self.fades_conds, recency, fade_factor)
                    s2 = np.clip(state + x @ W[j], 0, 10)
                    d = goal_distance(s2, goal, self.variables)
                    f = j if first is None else first
                    if d == 0:
                        return int(f)
                    children.append((d, f, s2, advance_structure(mem, j, pred, len(recency))))
                    if d < best[0] - 1e-9:
                        best = (d, f)
            children.sort(key=lambda c: (c[0], c[1]))
            beam = [(s2, m2, f) for d, f, s2, m2 in children[:self.width]]
        return int(best[1])

    def observe(self, s, k, s_next, goal):
        X = hypothesis_features(s, k, self.memory, self.K, self.grid, self.needs_conds, self.fades_conds,
                                self.recency, self.fade_factor)
        self.belief.observe(k, X, np.asarray(s_next, float) - np.asarray(s, float))
        _, pred, _, _ = self.structure(False)
        self.memory = advance_structure(self.memory, k, pred, len(self.recency))

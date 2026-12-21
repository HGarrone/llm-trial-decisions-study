"""
Conjecture and refutation with tied effects (policy forecast-plan-tied-<tag>): like refute_policy.py, but the effect of
an action out of order or with its need not met is not free: it is the normal effect times the construction factors of
the benchmark (chain step out of order, need not met, losses doubled). A wrong hypothesis then predicts harm that
does not come, and the trials refute it.
"""
import numpy as np
from antibandit import holds
from refute_policy import condition_lists, log_prior, pred_options
from tied_belief import TiedBelief
from world import goal_distance


def tied_factors(rules):
    """rules: dict with keys a2_wrong, a3_wrong, context_wrong (negative numbers) and loss_factor.
    Returns array F of shape (4, 2); rows: 0 in order, 1 second step out of order,
    2 third step out of order, 3 need not met; columns: 0 positive, 1 negative."""
    F = np.zeros((4, 2), dtype=float)
    F[0] = [1, 1]
    F[1] = [rules["a2_wrong"] * rules["loss_factor"], -rules["a2_wrong"]]
    F[2] = [rules["a3_wrong"] * rules["loss_factor"], -rules["a3_wrong"]]
    F[3] = [rules["context_wrong"] * rules["loss_factor"], -rules["context_wrong"]]
    return F


def tied_grid(K, n_conds=10):
    """Returns (li, ni, fi): int arrays of length (2K - 1) * (n_conds + 1) ** 2,
    li-major, then ni, then fi. li = 0: no predecessor; li = 1..K-1: second step;
    li = K..2K-2: third step. ni/fi range over 0..n_conds (0 = no condition)."""
    per = (n_conds + 1) ** 2
    li = np.repeat(np.arange(2 * K - 1), per)
    ni = np.tile(np.repeat(np.arange(n_conds + 1), n_conds + 1), 2 * K - 1)
    fi = np.tile(np.tile(np.arange(n_conds + 1), n_conds + 1), 2 * K - 1)
    return li, ni, fi


def tied_pred(K, j, l):
    """Returns (predecessor or -1, level) of index l in the tied grid:
    level 1 for l = 0, level 2 for l in 1..K-1 (second step), level 3 for l in K..2K-2."""
    options = pred_options(K, j)
    if l == 0:
        return -1, 1
    if l < K:
        return options[l], 2
    return options[l - K + 1], 3


def tied_log_prior(answers, j, ids, texts, variables, eps=0.2):
    """lp = log_prior(...) has length K * 121; reshape to (K, 121).
    Return the (2K - 1) * 121 vector: row 0 as it is, rows 1..K-1 shifted by -log(2),
    then the same shifted rows again."""
    K = len(ids)
    lp = np.asarray(log_prior(answers, j, ids, texts, variables, eps)).reshape(K, 121)
    log2 = np.log(2)
    rows = [lp[0]]
    for i in range(1, K):
        rows.append(lp[i] - log2)
    for i in range(1, K):
        rows.append(lp[i] - log2)
    return np.concatenate(rows)


def tied_category(s, memory, pred, level, need):
    """need = None or a condition tuple. 3 if need is not None and not holds(s, need);
    else 0 if level == 1; else ok = memory[0] == pred and (level == 2 or memory[2]);
    return 0 if ok else level - 1."""
    if need is not None and not holds(s, need):
        return 3
    if level == 1:
        return 0
    ok = memory[0] == pred and (level == 2 or memory[2])
    return 0 if ok else level - 1


def tied_features(s, j, memory, K, grid, needs_conds, fades_conds, recency, fade_factor, F):
    """Returns array X of shape (H, 2, 8): X[h, g] = [1, (s - 5) / 5 (5 numbers), r, annoy]
    with r = F[cat, g] * m * ff, ff = fade_factor if (cat != 3 and fi > 0 and
    holds(s, fades_conds[fi - 1])) else 1.0,
    m = recency[memory[1].index(j)] if j in memory[1] else 1.0,
    annoy = 1.0 if memory[1][:1] == (j,) else 0.0."""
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
    ok_l = (memory[0] == pred) & ((level == 2) | memory[2])
    cat_l = np.where(level == 1, 0, np.where(ok_l, 0, level - 1))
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


class TiedRefutePolicy:
    """Keeps every hypothesis per action, weighs it by prior x evidence, plans on one Thompson sample."""
    def __init__(self, name, variables, ids, texts, rules, answers=None, eps=0.2, sd_drift=0.5, sd_effect=1.5,
                 depth=3, width=8, seed=0):
        self.name = name
        self.variables = variables
        self.ids = ids
        self.texts = texts
        self.rules = rules
        self.answers = answers
        self.eps = eps
        self.depth = depth
        self.width = width
        self.K = len(texts)
        self.recency = rules["recency"]
        self.fade_factor = rules["fade_factor"]
        self.F = tied_factors(rules)
        self.grid = tied_grid(self.K)
        self.needs_conds, self.fades_conds = condition_lists(len(variables))
        self.li, self.ni, self.fi = self.grid
        self.sd = np.array([sd_drift] * 6 + [sd_effect, sd_effect])
        self.rng = np.random.default_rng(seed)
        self.belief = None
        self.memory = (-1, (), False)

    def new_partner(self):
        """Start again from the prior."""
        self.belief = TiedBelief([tied_log_prior(self.answers, j, self.ids, self.texts, self.variables, self.eps)
                                 for j in range(self.K)], self.sd, mean_effect=getattr(self, "mean_effect", None))
        self.belief.tau = getattr(self, "tau", 1.0)

    def start_episode(self, s, goal):
        """Build the belief at the first episode; reset the memory of the episode."""
        if self.belief is None:
            self.new_partner()
        self.memory = (-1, (), False)

    def rules_of(self, j, h):
        """(predecessor, level, need, fade) of hypothesis h of action j."""
        pred, level = tied_pred(self.K, j, self.li[h])
        need = self.needs_conds[self.ni[h] - 1] if self.ni[h] else None
        fade = self.fades_conds[self.fi[h] - 1] if self.fi[h] else None
        return (pred, level, need, fade)

    def advance(self, memory, j, pred, level):
        """The memory after action j; the flag says j was done in order."""
        ok = level == 1 or (memory[0] == pred and (level == 2 or memory[2]))
        return (j, ((j,) + memory[1])[:len(self.recency)], bool(ok))

    def change(self, s, j, memory, rule, w, g):
        """Predicted change of the state after action j under one rule and one sample of the effects."""
        pred, level, need, fade = rule
        cat = tied_category(s, memory, pred, level, need)
        ff = self.fade_factor if cat != 3 and fade is not None and holds(s, fade) else 1.0
        m = self.recency[memory[1].index(j)] if j in memory[1] else 1.0
        annoy = 1.0 if memory[1][:1] == (j,) else 0.0
        return w[0] + (s - 5) / 5 @ w[1:6] + self.F[cat][g] * ff * m * w[6] + annoy * w[7]

    def act(self, s, goal):
        """First action of the best sequence planned on one sampled structure and one sample of the effects."""
        K = self.K
        rules = [None] * K
        ws = [None] * K
        gs = [None] * K
        for j in range(K):
            h = self.belief.sample_index(j, self.rng)
            rules[j] = self.rules_of(j, h)
            ws[j], gs[j] = self.belief.sample_weights(j, h, self.rng)
        beam = [(np.asarray(s, float), self.memory, None)]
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

    def features(self, s, k):
        """Features of every hypothesis of action k done from s after self.memory (tied_features)."""
        return tied_features(s, k, self.memory, self.K, self.grid,
                             self.needs_conds, self.fades_conds, self.recency, self.fade_factor, self.F)

    def observe(self, s, k, s_next, goal):
        """Update the belief of action k with the observed change of the state."""
        X = self.features(np.asarray(s, float), k)
        self.belief.observe(k, X, np.asarray(s_next, float) - np.asarray(s, float))
        pred, level, _, _ = self.rules_of(k, self.belief.map_index(k))
        self.memory = self.advance(self.memory, k, pred, level)

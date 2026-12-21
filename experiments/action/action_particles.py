"""Weighted guesses about one action, corrected by feedback that does not show the state (see feedback_policy.py)."""
import numpy as np
from scipy.special import expit, ndtr

def shortfall(S, goal, variables):
    S = np.asarray(S)
    idx = {name: i for i, name in enumerate(variables)}
    out = np.zeros(S.shape[:-1])
    for cond in goal["conds"]:
        name, rel, thr = cond
        x = S[..., idx[name]]
        if rel == ">=":
            out = out + np.maximum(0.0, thr - x)
        else:
            out = out + np.maximum(0.0, x - thr)
    return out

class ActionParticles:
    """Weighted guesses ("particles") about one action: a rule index h and an effect e (5 numbers). Feedback changes their weights."""
    sd_b = 0.3

    def __init__(self, log_prior, mean_effect, M=1000, sd=1.0, seed=0):
        log_prior = np.asarray(log_prior, dtype=float)
        H = len(log_prior)
        lp = log_prior - log_prior.max()
        e_lp = np.exp(lp)
        self.p = e_lp / e_lp.sum()
        self.H = H
        self.log_prior = log_prior
        self.mean_effect = np.asarray(mean_effect, dtype=float)
        self.M = M
        self.sd = sd
        self.rng = np.random.default_rng(seed)
        self.h = self.rng.choice(H, size=M, p=self.p)
        self.e = self.mean_effect + sd * self.rng.normal(size=(M, 5))
        self.b = self.sd_b * self.rng.normal(size=(M, 5))              # change that happens whatever the action
        self.logw = np.zeros(M)
        self.factors = []

    def loglik(self, h, e, b, f, goal, variables):
        R, base, d0, outcome = f
        R = np.asarray(R)
        base = np.asarray(base, dtype=float)
        delta = R.shape[0] * b
        for i in range(R.shape[0]):
            coef = np.where(e >= 0, R[i, h, 0][:, None], R[i, h, 1][:, None])
            delta = delta + coef * e
        d = shortfall(np.clip(base + delta, 0.0, 10.0), goal, variables)
        if isinstance(outcome, (bool, np.bool_)):
            p = expit((0.5 - d) / 0.5)
            p = p if outcome else 1.0 - p
        else:
            x = d0 - d
            up = ndtr((x - 0.5) / 0.6)
            down = ndtr((-x - 0.5) / 0.6)
            if outcome == 1:
                p = up
            elif outcome == -1:
                p = down
            else:
                p = 1.0 - up - down
        return np.log(np.clip(p, 0.02, 0.98))

    def weights(self):
        w = np.exp(self.logw - self.logw.max())
        return w / w.sum()

    def add(self, f, goal, variables):
        self.factors.append(f)
        self.logw = self.logw + self.loglik(self.h, self.e, self.b, f, goal, variables)
        w = self.weights()
        if 1.0 / np.sum(w ** 2) < self.M / 2:
            self.renew(goal, variables)

    def renew(self, goal, variables, sweeps=2):
        idx = self.rng.choice(self.M, size=self.M, p=self.weights())
        self.h = self.h[idx]
        self.e = self.e[idx]
        self.b = self.b[idx]
        self.logw = np.zeros(self.M)

        def total(h, e, b):
            t = -np.sum(b ** 2, axis=1) / (2.0 * self.sd_b ** 2)
            for f in self.factors:
                t = t + self.loglik(h, e, b, f, goal, variables)
            t = t - np.sum((e - self.mean_effect) ** 2, axis=1) / (2.0 * self.sd ** 2)
            return t

        for _ in range(sweeps):
            e2 = self.e + 0.4 * self.rng.normal(size=self.e.shape)
            b2 = self.b + 0.15 * self.rng.normal(size=self.b.shape)
            h2 = self.rng.choice(self.H, size=self.M, p=self.p)
            h2 = np.where(self.rng.random(self.M) < 0.3, h2, self.h)
            accept = np.log(self.rng.random(self.M)) < (total(h2, e2, b2) - total(self.h, self.e, self.b))
            self.h = np.where(accept, h2, self.h)
            self.e = np.where(accept[:, None], e2, self.e)
            self.b = np.where(accept[:, None], b2, self.b)

    def best(self):
        w = self.weights()
        l = self.h // 121
        n = (self.h // 11) % 11
        k = self.h % 11
        lw = np.zeros(self.H // 121)
        for li in range(len(lw)):
            lw[li] = w[l == li].sum()
        l_star = int(np.argmax(lw))
        mask = l == l_star
        nm = n[mask]
        km = k[mask]
        ww = w[mask]
        n_vals = np.unique(nm)
        n_w = np.array([ww[nm == v].sum() for v in n_vals])
        n_star = int(n_vals[np.argmax(n_w)])
        k_vals = np.unique(km)
        k_w = np.array([ww[km == v].sum() for v in k_vals])
        k_star = int(k_vals[np.argmax(k_w)])
        e_star = np.sum(ww[:, None] * self.e[mask], axis=0) / ww.sum()
        b_star = np.sum(ww[:, None] * self.b[mask], axis=0) / ww.sum()
        return (l_star * 121 + n_star * 11 + k_star, e_star, b_star)

    def draw(self):
        w = self.weights()
        idx = self.rng.choice(self.M, p=w)
        return int(self.h[idx]), self.e[idx].copy(), self.b[idx].copy()

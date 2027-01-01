"""Belief of the tied refutation: one evidence per hypothesis about the rules of an action (see tied_refute.py)."""
import numpy as np
from scipy.special import log_ndtr, ndtr, ndtri


class TiedBelief:
    """Per action: for every hypothesis and sign of the normal effect, a Bayesian linear regression whose effect weight
    (number 6) is restricted to that sign; the sign is summed out separately for each of the 5 outputs."""
    def __init__(self, logpriors, sd, sd_noise=0.6, mean_effect=None):
        # logpriors: list of K arrays (H,); sd: array of 8 prior standard deviations
        self.tau = 1.0                                             # randomness of the samples (1: Thompson, 0: none)
        self.logpriors = [np.array(lp, dtype=float).copy() for lp in logpriors]
        self.sd = np.array(sd, dtype=float)
        self.sd_noise = float(sd_noise)
        self.K = len(logpriors)
        self.H = self.logpriors[0].shape[0]
        self.Sigma = []
        self.b = []
        self.logev = []
        self.score = []
        for j in range(self.K):
            Sigma = np.zeros((self.H, 2, 8, 8))
            for i in range(8):
                Sigma[:, :, i, i] = self.sd[i] ** 2
            self.Sigma.append(Sigma)
            self.b.append(np.zeros((self.H, 2, 8, 5)))
            if mean_effect is not None:                                # prior mean of the effect of action j (5 numbers)
                self.b[j][:, :, 6, :] = np.asarray(mean_effect[j]) / self.sd[6] ** 2
            self.logev.append(np.zeros((self.H, 2, 5)))
            self.score.append(self.logpriors[j].copy())

    def observe(self, j, X, y):
        # X (H, 2, 8), y (5,). No Python loops over H.
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        Sigma = self.Sigma[j]
        b = self.b[j]
        Sx = np.einsum("hgpq,hgq->hgp", Sigma, X)
        q = np.einsum("hgp,hgp->hg", X, Sx)
        mean = np.einsum("hgp,hgpd->hgd", Sx, b)
        var = self.sd_noise ** 2 + q
        self.logev[j] += -0.5 * np.log(2 * np.pi * var)[..., None] - (y - mean) ** 2 / (2 * var[..., None])
        self.Sigma[j] = Sigma - np.einsum("hgp,hgq->hgpq", Sx, Sx) / var[..., None, None]
        self.b[j] = b + np.einsum("hgp,d->hgpd", X, y) / self.sd_noise ** 2
        ss = self.sign_scores(j)
        self.score[j] = self.logpriors[j] + np.logaddexp(ss[:, 0, :], ss[:, 1, :]).sum(axis=1)

    def sign_scores(self, j, h=None):
        # (H, 2, 5), or (2, 5) for one hypothesis h
        pick = slice(None) if h is None else slice(h, h + 1)
        Sigma, b, logev = self.Sigma[j][pick], self.b[j][pick], self.logev[j][pick]
        mu = np.einsum("hgq,hgqd->hgd", Sigma[:, :, 6], b)
        s = np.sqrt(Sigma[:, :, 6, 6])
        sign = np.array([1.0, -1.0])
        ss = logev + log_ndtr(sign[:, None] * mu / s[:, :, None])
        return ss if h is None else ss[0]

    def posterior(self, j):
        score = self.score[j]
        e = np.exp(score - score.max())
        return e / e.sum()

    def map_index(self, j):
        return int(np.argmax(self.score[j]))

    def sample_index(self, j, rng):
        if self.tau == 0:
            return self.map_index(j)
        p = self.posterior(j) ** (1 / self.tau)
        return int(rng.choice(self.H, p=p / p.sum()))

    def sample_weights(self, j, h, rng):
        ss = self.sign_scores(j, h)
        w = np.zeros((8, 5))
        g = np.zeros(5, dtype=int)
        for d in range(5):
            p1 = 1.0 / (1.0 + np.exp(ss[0, d] - ss[1, d]))
            g[d] = int(0.5 + (rng.random() - 0.5) * self.tau < p1)
            S = self.Sigma[j][h, g[d]]
            m = S @ self.b[j][h, g[d]][:, d]
            L = np.linalg.cholesky((S + S.T) / 2 + 1e-9 * np.eye(8))
            v = m + self.tau * (L @ rng.standard_normal(8))
            sign = 1 - 2 * g[d]
            s = np.sqrt(S[6, 6])
            u = 0.5 + (rng.random() - 0.5) * self.tau
            c = ndtr(sign * m[6] / s)
            e = m[6] - sign * s * ndtri(max(u * c, 1e-300))
            v = v + S[:, 6] / S[6, 6] * (e - v[6])
            w[:, d] = v
        return w, g

    def effect_means(self):
        """The learned effect of every action, shape (K, 5): for action j, with h = map_index(j), output d is
        p1 * m1 + (1 - p1) * m0, where m_g is weight 6 of the posterior mean for sign g and p1 the probability of
        sign 1."""
        out = np.zeros((self.K, 5))
        for j in range(self.K):
            h = self.map_index(j)
            ss = self.sign_scores(j, h)
            p1 = 1.0 / (1.0 + np.exp(ss[0] - ss[1]))
            m0 = (self.Sigma[j][h, 0] @ self.b[j][h, 0])[6]
            m1 = (self.Sigma[j][h, 1] @ self.b[j][h, 1])[6]
            out[j] = p1 * m1 + (1.0 - p1) * m0
        return out

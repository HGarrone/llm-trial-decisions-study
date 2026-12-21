"""
Learners that build, from the agent's own trials, a model of what each action does.

JointBayesLinear: a Bayesian linear forecaster of the change of the state, Delta s = phi(s) @ W[k], for all K actions
at once, with phi(s) = [1, (s - 5) / 5] (the intercept is the effect in the middle state). The prior has a mean M0
(zero, or the effects conjectured by the LLM) and a covariance in which the intercepts of two actions can be
correlated by a similarity matrix C between the actions (analogy: a trial of one action also informs similar
actions). The posterior is exact (Gaussian, known noise).

LinUCB: the classic contextual bandit, model free: one ridge regression per action of the reward on a context, and
the action with the highest upper confidence bound.
"""
import numpy as np

N_VARS = 5
N_FEAT = 6


def features(s):
    """phi(s) = [1, (s - 5) / 5] as an array of N_FEAT numbers."""
    return np.concatenate([[1.0], (np.asarray(s, dtype=np.float64) - 5.0) / 5.0])


class JointBayesLinear:
    """Exact Bayesian linear regression of Delta s on phi(s), jointly for all actions."""

    def __init__(self, n_actions, prior_mean=None, similarity=None, sd_intercept=1.5, sd_slope=1.5, sd_noise=0.6):
        self.K = n_actions
        P = self.K * N_FEAT
        self.sd_noise = sd_noise
        if prior_mean is None:
            self.M0 = np.zeros((P, N_VARS))
        else:
            self.M0 = np.asarray(prior_mean, dtype=np.float64).reshape(P, N_VARS).copy()
        C = np.eye(self.K) if similarity is None else np.asarray(similarity, dtype=np.float64)
        S0 = np.zeros((P, P))
        for k in range(self.K):
            for j in range(self.K):
                S0[k * N_FEAT, j * N_FEAT] = sd_intercept ** 2 * C[k, j]
        for k in range(self.K):
            for f in range(1, N_FEAT):
                S0[k * N_FEAT + f, k * N_FEAT + f] = sd_slope ** 2
        S0 = S0 + 1e-9 * np.eye(P)
        self.L0 = np.linalg.inv(S0)
        self.Lam = self.L0.copy()
        self.b = self.L0 @ self.M0
        self.n = np.zeros(self.K, dtype=int)
        self._M = None
        self._chol = None

    def _phi(self, s, k):
        """The joint feature vector: phi(s) in the block of action k, zeros elsewhere."""
        x = np.zeros(self.K * N_FEAT)
        x[k * N_FEAT:(k + 1) * N_FEAT] = features(s)
        return x

    def observe(self, s, k, s_next):
        """Add one trial: action k taken in state s gave state s_next."""
        x = self._phi(s, k)
        y = np.asarray(s_next, dtype=np.float64) - np.asarray(s, dtype=np.float64)
        self.Lam += np.outer(x, x) / self.sd_noise ** 2
        self.b += np.outer(x, y) / self.sd_noise ** 2
        self.n[k] += 1
        self._M = None
        self._chol = None

    def posterior(self):
        """Posterior mean (P x N_VARS) and the Cholesky factor of the posterior covariance (P x P)."""
        if self._M is None:
            cov = np.linalg.inv(self.Lam)
            cov = (cov + cov.T) / 2
            self._M = cov @ self.b
            self._chol = np.linalg.cholesky(cov + 1e-10 * np.eye(len(cov)))
        return self._M, self._chol

    def predict(self, s):
        """Predicted change of the state for every action: mean (K x N_VARS) and standard deviation (K,) of each
        component (the same for the five variables), noise included."""
        M, Lc = self.posterior()
        mean = np.zeros((self.K, N_VARS))
        sd = np.zeros(self.K)
        for k in range(self.K):
            x = self._phi(s, k)
            mean[k] = x @ M
            v = Lc.T @ x
            sd[k] = np.sqrt(v @ v + self.sd_noise ** 2)
        return mean, sd

    def sample(self, s, rng):
        """One Thompson sample of the change of the state for every action (K x N_VARS)."""
        M, Lc = self.posterior()
        W = M + Lc @ rng.standard_normal(M.shape)
        return np.stack([self._phi(s, k) @ W for k in range(self.K)])


class LinUCB:
    """Disjoint LinUCB (Li et al., 2010): one ridge regression per action of the reward on the context."""

    def __init__(self, n_actions, dim, alpha=1.0):
        self.alpha = alpha
        self.A = np.stack([np.eye(dim) for _ in range(n_actions)])
        self.b = np.zeros((n_actions, dim))

    def choose(self, x, offset=None):
        """The action with the highest upper confidence bound for the context x; `offset` (one number per action, or
        None) is added to every estimate (a prior guess of the reward that the regression corrects)."""
        x = np.asarray(x, dtype=np.float64)
        best, best_k = -np.inf, 0
        for k in range(len(self.b)):
            Ai = np.linalg.inv(self.A[k])
            theta = Ai @ self.b[k]
            u = theta @ x + self.alpha * np.sqrt(x @ Ai @ x)
            if offset is not None:
                u = u + offset[k]
            if u > best:
                best, best_k = u, k
        return best_k

    def update(self, k, x, reward):
        """Add one observation."""
        x = np.asarray(x, dtype=np.float64)
        self.A[k] += np.outer(x, x)
        self.b[k] += reward * x


def similarity_matrix(emb, length=None):
    """Gaussian-kernel similarity between actions from their text embeddings (one row each): C[k, j] =
    exp(-d^2 / (2 length^2)) with d the distance of the normalised embeddings; length defaults to the median of the
    off-diagonal distances."""
    E = np.asarray(emb, dtype=np.float64)
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    D2 = np.clip(2.0 - 2.0 * (E @ E.T), 0.0, None)
    if length is None:
        K = len(E)
        off = np.sqrt(D2[~np.eye(K, dtype=bool)])
        length = float(np.median(off))
    return np.exp(-D2 / (2 * length ** 2))

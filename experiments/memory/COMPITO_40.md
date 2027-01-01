# COMPITO 40 — read the learned effect of every action from the belief (tied_belief.py)

File to change: `tied_belief.py` only. Add ONE new method to the class `TiedBelief`; small targeted change, do not
rewrite the file and do not change the other methods.

## What exists (read tied_belief.py)
For action `j`, hypothesis `h` and sign `g` (0 or 1), `self.Sigma[j][h, g]` is an 8 x 8 covariance and
`self.b[j][h, g]` an 8 x 5 array; the posterior mean of the 8 weights for output `d` is
`self.Sigma[j][h, g] @ self.b[j][h, g][:, d]`. Weight number 6 is the effect of the action. `self.map_index(j)` is
the most probable hypothesis; `self.sign_scores(j, h)` returns a (2, 5) array `ss`; the probability of sign 1 for
output d is `1 / (1 + exp(ss[0, d] - ss[1, d]))` (as in `sample_weights`).

## New method
```
def effect_means(self):
    """The learned effect of every action, shape (K, 5): for action j, with h = map_index(j), output d is
    p1 * m1 + (1 - p1) * m0, where m_g is weight 6 of the posterior mean for sign g and p1 the probability of
    sign 1."""
```
Return a numpy array of floats, shape (self.K, 5). No randomness.

## Test
Create a NEW file `test_effect_means.py`:
1. `K = 3`, `logpriors = [np.zeros(4) for _ in range(K)]`, `sd = np.full(8, 1.0)`,
   `M = np.arange(15, dtype=float).reshape(3, 5) / 10`. `bel = TiedBelief(logpriors, sd, mean_effect=M)`.
   With no observation `np.allclose(bel.effect_means(), M)` must be True.
2. With `rng = np.random.default_rng(0)` call `bel.observe(1, rng.normal(size=(4, 2, 8)), rng.normal(size=5))`
   five times; check the result has shape (3, 5), is finite, and row 0 and row 2 are still equal to M's rows 0 and 2.
Print "OK". Run `python test_effect_means.py`.

import numpy as np
from tied_belief import TiedBelief

K = 3
logpriors = [np.zeros(4) for _ in range(K)]
sd = np.full(8, 1.0)
M = np.arange(15, dtype=float).reshape(3, 5) / 10
bel = TiedBelief(logpriors, sd, mean_effect=M)
assert np.allclose(bel.effect_means(), M)

rng = np.random.default_rng(0)
for _ in range(5):
    bel.observe(1, rng.normal(size=(4, 2, 8)), rng.normal(size=5))
r = bel.effect_means()
assert r.shape == (3, 5)
assert np.isfinite(r).all()
assert np.allclose(r[0], M[0])
assert np.allclose(r[2], M[2])
print("OK")
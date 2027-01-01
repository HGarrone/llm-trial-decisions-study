# COMPITO 33 — label the steps with the learned effect model (add one function to subtask_graph.py)

File to change: `subtask_graph.py` only: add one new function at the end, do not change the existing ones.
Add a test at the end of `test_subtask_graph.py` (do not change its existing tests).

## Why

`step_labels` decides whether an action worked by comparing the observed change with a fixed guess of its effect; it
is often wrong because the real effect depends on the state. The agent has a better model: the belief of the
refutation arm (`arm.belief`, a `TiedBelief` from `tied_belief.py`; read that file). For an action k and its most
likely hypothesis, `arm.belief.sample_weights(k, h, rng)` returns `(w, g)`: `w` is an 8 x 5 array of regression
weights and `g` an array of 5 ints in {0, 1}. The predicted change of output d is
`x_d @ w[:, d]` with the feature row `x_d = [1, (s - 5) / 5 (5 numbers), r, annoy]` and
`r = arm.F[cat, g[d]] * m`, where `cat` = 0 when the action works and 1 when it does not, `m` the recency factor and
`annoy` 1.0 if the same action was done just before, else 0.0.

## New function

`belief_labels(attempt, arm)`
- `attempt`: list of `(s, k, y)` (state before, action index, observed change, numpy arrays of 5 floats).
- Save `tau = arm.belief.tau`, set `arm.belief.tau = 0.0` (no randomness), and restore it at the end.
- `rng = np.random.default_rng(0)`.
- For every step t with action k:
  - `recent` = the actions of the previous steps of this attempt, most recent first, at most `len(arm.recency)` of them;
    `m = arm.recency[recent.index(k)] if k in recent else 1.0`; `annoy = 1.0 if recent[:1] == [k] else 0.0`.
  - `h = arm.belief.map_index(k)`; `w, g = arm.belief.sample_weights(k, h, rng)`.
  - For cat in (0, 1): `pred[cat]` = array of 5 numbers, `pred[cat][d] = x_d @ w[:, d]` with `x_d` as above.
  - Label 1 if `np.sum((y - pred[0]) ** 2) < np.sum((y - pred[1]) ** 2)`, else 0.
- Returns the list of labels (ints).

## Test

Make a tiny fake `arm` with `types.SimpleNamespace`: `K = 2`, `recency = [0.5, 0.6, 0.7, 0.8]`,
`F = np.array([[1.0, 1.0], [-0.25, -0.25]])`, and a fake `belief` object (a small class) with `tau = 1.0`,
`map_index(k)` returning 0 and `sample_weights(k, h, rng)` returning `(w, np.zeros(5, int))` where `w` is 8 x 5
zeros except `w[6, :] = 2.0`. Then with `s = np.full(5, 5.0)`:
- attempt `[(s, 0, np.full(5, 2.0)), (s, 1, np.full(5, -0.5))]` gives labels `[1, 0]`
  (prediction when it works: 2.0 per output; when it does not: -0.5).
- after the call `arm.belief.tau == 1.0` again.

Run `python test_subtask_graph.py`.

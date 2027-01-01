# COMPITO 34 — pair nodes: ordered pairs of actions as features of the rules (subtask_graph.py)

File to change: `subtask_graph.py` only. Small targeted changes, do not rewrite the file. With the new option off
(`pairs=False`, the default) every function must behave exactly as today. Add tests at the end of
`test_subtask_graph.py` without changing the existing ones.

## Why

The features of `recency_features` say which actions were done (and worked) recently, not in which order. A *pair
node* `(a, b)` means "a, then b at the next step, both worked"; with it, a rule can say that the ordered pair a→b
makes an action possible.

## Changes

1. New function `pair_features(actions, ok, K, W=4)`: numpy array of shape (len(actions), K * K * W); row t,
   column `(a * K + b) * W + (j - 1)` is 1.0 if some step i with `t - j <= i <= t - 1` and `i >= 1` has
   `actions[i - 1] == a`, `actions[i] == b`, `ok[i - 1] == 1` and `ok[i] == 1`, else 0.0 (j = 1..W; the pair ends at
   step i).
2. `fit_rules(..., pairs=False)`: new keyword parameter at the end. When True, the feature row of a step is the
   concatenation `[recency_features row, pair_features row]` (same attempt, same labels). When reading the tree, a
   feature index `f < K * W` is the single literal `(a, j)` as today; a feature `f >= K * W` is the pair literal
   `("pair", a, b, j)` with `q = f - K * W`, `a = (q // W) // K`, `b = (q // W) % K`, `j = q % W + 1`.
   In `_normalize_alternative`, keep single literals as today and pair literals as they are (sorted after the single
   ones, without repeats).
3. `rule_holds(alt_list, recent)`: a pair literal `("pair", a, b, j)` is satisfied if for some i with
   `1 <= i <= j` (positions in `recent`, most recent first, 1-based) `recent[i - 1] == (b, 1)` and
   `recent[i] == (a, 1)` (so b was done at that step and a just before it). Single literals as today.

## Test

- `pair_features([1, 2, 3], [1, 1, 1], K=4, W=2)`: row 2, column `(1 * 4 + 2) * 2 + 0` is 1.0 (pair 1→2 ended one
  step back); column `(2 * 4 + 1) * 2 + 0` is 0.0 (the order 2→1 did not happen).
- `rule_holds([(("pair", 1, 2, 1),)], [(2, 1), (1, 1)])` is True; with `[(1, 1), (2, 1)]` it is False.
- Synthetic history (K = 5, V = 2, G rows `[1.0, 0.0]`, 400 attempts of 6 random actions, rng seed 1): action 4 works
  only if the step before was action 2 and the one before that action 1 (both worked); the others always work; y as
  in the existing synthetic test. `fit_rules(history, G, 5, pairs=True)` gives a rule for 4 where some alternative
  contains `("pair", 1, 2, 1)`; `fit_rules(history, G, 5)` (pairs off) still runs and returns a dict.

Run `python test_subtask_graph.py`.

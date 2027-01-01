# COMPITO 35 — train an effect model by EM and label the steps with it (subtask_graph.py)

File to change: `subtask_graph.py` only: add two new functions at the end, do not change the existing ones. Add a
test at the end of `test_subtask_graph.py` without changing the existing tests.

## Why

To learn the rules we must know, at each step, whether the action worked. When it works its effect is
`f_a(s) = c_a + D_a @ ((s - 5) / 5)` (c_a: 5 numbers, D_a: 5 x 5), times the recency factor m; when it does not work
the effect is `wrong_factor * |f_a(s)|` (times m). We learn `c_a, D_a` for every action *name* `a` from training
data, without knowing which steps worked, by EM (alternate: fit the effect on the steps believed to work; relabel).

## Functions

1. `train_effects(data, init_labels, n_iter=8, wrong_factor=-0.25, ridge=1.0, recency=(0.5, 0.6, 0.7, 0.8))`
   - `data`: list of attempts; each attempt a list of `(s, name, y)` (numpy arrays of 5 floats, `name` a str).
   - `init_labels`: list (one per attempt) of lists of 0/1 (one per step): the starting guess.
   - For each step compute `m` from the earlier names of the same attempt, most recent first (at most
     `len(recency)`): `m = recency[recent.index(name)]` if the name is among them, else 1.0.
   - Repeat `n_iter` times:
     a. For every name: rows of the steps of that name labelled 1: `x = [1, (s - 5) / 5]` (6 numbers), target
        `y / m`. Ridge regression: `Wt = solve(X.T @ X + ridge * I, X.T @ Y)` (6 x 5). If a name has fewer than 6
        such rows keep its previous `Wt` (start: zeros).
     b. Relabel every step: `f = x @ Wt[name]`; `p_ok = m * f`; `p_no = m * wrong_factor * np.abs(f)`; label 1 if
        `sum((y - p_ok) ** 2) < sum((y - p_no) ** 2)` else 0.
   - Returns `(model, labels)`: `model` a dict name -> Wt (6 x 5 numpy array), `labels` the final labels (same shape
     as `init_labels`).

2. `model_labels(attempt_named, model, wrong_factor=-0.25, recency=(0.5, 0.6, 0.7, 0.8))`
   - `attempt_named`: list of `(s, name, y)`. Labels each step as in step b with the given model (a name missing
     from `model` gets label 1). Returns a list of ints.

## Test

Synthetic: 3 names "a", "b", "c"; true `c_a = [0, 0, 0, 0, 2.0]`, `c_b = [0, 0, 2.0, 0, 0]`,
`c_c = [0, 1.5, 0, 0, 1.0]`, all `D = 0`. 300 attempts of 5 steps, rng seed 2: state s uniform in [2, 8]^5, name
random, the step works with probability 0.6 (true label), y = m * f or m * (-0.25) * |f| plus normal noise sd 0.2.
Start labels: the true labels with 35% of them flipped at random. After `train_effects`, the labels agree with the
true ones in more than 90% of the steps, and `model_labels` on a new attempt made the same way agrees in more than
85% (over 50 new attempts).

Run `python test_subtask_graph.py`.

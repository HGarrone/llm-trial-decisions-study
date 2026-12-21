# Task 7: create the file `conditions.py` (one new file, do not change any other file)

Pure functions, numpy only, short docstrings, lines up to 120 characters. Actions are integers 0..K-1.
An **alternative** is a tuple of 1 or 2 actions that prepare another one: `(p,)` or `(q, p)` (both must have been done). `need` is a dict
action -> list of alternatives: the action is "in order" when at least one of its alternatives holds; an action not in `need` is always in order.
An **attempt** is a list of steps `(s, k, y)`: state before (array of 5), action, observed change (array of 5).

1. `ages(done)`: done = tuple of `(action, in_order)` of the last actions, most recent first. Returns a dict action -> age (1 = just before) of the most recent time
   the action was done IN ORDER; only the first 4 entries of done count.
2. `holds_alt(alt, age)`: True if `age.get(alt[-1], 99) == 1` and every other action of alt is in age.
3. `in_order(k, age, need)`: True if k is not in need or any alternative of need[k] holds.
4. `walk(history, need, gap=4)`: for every step of every attempt a tuple `(k, s, y, age, ok, recent)`: age = ages of the steps before it in the same attempt (using need to say
   which were in order), ok = in_order(k, age, need), recent = True if k was already done in the previous `gap` steps of the attempt. In order of time.
5. `class Evidence`, `__init__(self, history, need, K, G, sd_drift=0.5, sd_base=2.0, sd_pair=2.0, noise=0.5)`: keeps the rows of `walk` that are not recent
   (`self.rows`), and fits the common model, a Bayesian linear regression. Features: `[1, (s - 5) / 5 (5 numbers)]`, one-hot of k (K columns), then one column for each
   action of sorted(need), equal to 1 when that action is done and ok is True. Prior sd: sd_drift (6), sd_base (K), sd_pair (the rest), mean 0.
   `C = inv(X.T @ X / noise**2 + diag(1 / sd**2))`, `M = C @ X.T @ Y / noise**2`. `self.left = Y - (clip(start + X @ M, 0, 10) - start)` (start = the states s, (R, 5)).
   `self.unit` = G / max(norm of each row, 1e-9). `self.base` = dict k -> `(M[6 + k] @ unit[k], sqrt(C[6 + k, 6 + k]))` for the actions seen. With no rows: base = {}.
   - `test(self, k, alt)` -> `(value, z, n)`: the rows ii of action k with ok False or k not in need, and in which alt holds (holds_alt with the row's age). If none: `(0.0, 0.0, 0)`.
     Else `x = X[ii].sum(0)`, `v = n / noise**2 + 1 / sd_pair**2 - x @ C @ x / noise**4`, `value = left[ii].sum(0) @ unit[k] / noise**2 / v`, `z = value * sqrt(v)`.
   - `split(self, k, p, spread=2.0, t_min=4.0)` -> an action q or None: does k after p behave in two different ways, and does an earlier action q explain it? Rows of k (all of them,
     also ok True) in which `(p,)` holds; e = left[rows] @ unit[k]. None if fewer than 2 rows or max(e) - min(e) < spread. For every q other than k and p: present =
     q in the row's age; skip q if all or none are present; `t = (mean(e[present]) - mean(e[~present])) / (noise * sqrt(1/n1 + 1/n0))`. Returns the q with the highest t if
     that t >= t_min, else None.
6. `learn(history, need, K, G, tested, z_link=2.5, n_min=2, useful=0.6)`: returns a NEW need (do not change the old one). tested = an iterable of candidates `(k, alt)`.
   a. Drop: for every k and every alt of need[k]: `ev = Evidence(history, need without that alt, K, G)` (remove k if its list becomes empty), `(value, z, n) = ev.test(k, alt)`;
      drop alt if n >= 3 and value + 2 * (value / z if z else 1.0) < useful.
   b. Split: for every k and every single alternative `(p,)` still there: `q = Evidence(history, {everything without (p,) in need[k]}, K, G).split(k, p)`; if q is not None replace `(p,)` by `(q, p)`.
   c. Add: `ev = Evidence(history, the need so far, K, G)`. For every (k, alt) of tested not already in need[k] and with k not in alt: accept if z >= z_link and n >= n_min. For an action k without
      any alternative accept only the candidate with the highest z; for an action that already has one accept all. Do not accept a candidate just dropped in step a, nor a single
      `(p,)` when need[k] has `(q, p)`. Do not accept (k, alt) if k is, directly or through need, needed by an action of alt (no cycles).
7. `route(k, need, age, depth=4)`: the shortest list of actions to do now so that k can be done in order as the next one after them (k not included), or None. `[]` if in_order(k, age, need).
   Else for every alternative: for each of its actions in order, `route(that action, need, {}, depth - 1)` + [that action], joined; an action before the last one that is already in age is skipped.
   None if depth == 0 or no alternative has a route. The shortest, the first on ties.

Run `python test_conditions.py` when you are done: it must print "ok". Do not change the test.

# COMPITO 27 — how long a condition lasts: durations in conditions.py

File to change: `conditions.py`. New file: `test_durations.py`.
Make small targeted changes in `conditions.py`: do not rewrite the file. With `dur=None` (the default) every function
must give exactly the results of today. Do not touch any other file.

## Why

Today an alternative `alt` of an action k holds only if its last action `alt[-1]` was done (in order) **just before**
(`age == 1`). In the world, the condition made by a preparation lasts some actions: "near" made by sit_near lasts 4.
We add a duration per preparation action: `dur` is a dict `{action: d}` with d in 1..4 (missing action: d = 1). The
alternative holds if `alt[-1]` was done in order at most `dur.get(alt[-1], 1)` actions before (age ≤ d), and the other
actions of alt are in `age` as today. `ages()` keeps only the last 4 actions, so d ≤ 4.

## Changes in `conditions.py`

1. `holds_alt(alt, age, dur=None)`: last action condition becomes
   `age.get(alt[-1], 99) <= (dur or {}).get(alt[-1], 1)`; the rest unchanged. (With dur None: `<= 1` is the same as
   `== 1`, since ages start at 1.)
2. `in_order(k, age, need, dur=None)`: pass `dur` to `holds_alt`.
3. `walk(history, need, gap=4, dur=None)`: pass `dur` to `in_order`.
4. `route(k, need, age, depth=4, dur=None)`: pass `dur` to `in_order` and to the recursive `route` call.
5. `need_key` unchanged. `EvidenceCache.rows(self, history, need, K, dur=None)` and
   `_attempt_rows(self, attempt, need, K, dur=None)`: the cache key becomes
   `(need_key(need), tuple(sorted((dur or {}).items())))`, and `_attempt_rows` calls `walk([attempt], need, dur=dur)`.
6. `Evidence.__init__(..., cache=None, dur=None)`: store `self.dur = dur`; use `walk(history, need, dur=dur)` or
   `cache.rows(history, need, K, dur=dur)`; in `test` and `split` call `holds_alt(..., self.dur)`.
   Also store what the new method below needs: `self.sd_vec = sd` (the vector of prior standard deviations built in
   `__init__`), `self.Y = Y` (the array), and keep `self._X`, `self.C`, `self.noise`. When there are no rows, set
   `self.Y = None`.
7. New method `Evidence.log_evidence(self)`: the log marginal likelihood of the linear Gaussian model used by the fit,
   summed over the 5 outputs (each output column `y_d` of `self.Y` independent, same `X`):
   ```
   if self.Y is None: return 0.0
   n = X.shape[0]; s2 = self.noise ** 2
   logdetS0 = float(np.sum(np.log(self.sd_vec ** 2)))
   sign, logdetC = np.linalg.slogdet(self.C)
   total = 0.0
   for d in range(Y.shape[1]):
       y = Y[:, d]; b = X.T @ y / s2
       total += -0.5 * n * np.log(2 * np.pi * s2) - 0.5 * logdetS0 + 0.5 * logdetC - 0.5 * (y @ y / s2 - b @ self.C @ b)
   return float(total)
   ```
   (`self.C` is already `inv(X.T X / s2 + diag(1 / sd^2))`.)
8. `learn(..., cache=None, consistent=False, dur=None)`: pass `dur=dur` to every `Evidence(...)` inside.
9. New function, after `learn`:
   ```
   def learn_durations(history, need, K, G, dur=None, max_d=4, cache=None):
       """For every action that is the last action of an alternative in need, choose its duration d in 1..max_d with
       the highest log evidence (other durations fixed; ties: the smaller d). One pass in sorted order of the actions.
       Returns a new dict with an entry for each such action."""
   ```
   - `new = dict(dur or {})`; `preps = sorted({alt[-1] for alts in need.values() for alt in alts})`;
   - for each `a` in `preps`: for d in 1..max_d: `trial = dict(new); trial[a] = d`;
     `le = Evidence(history, need, K, G, cache=cache, dur=trial).log_evidence()`; keep the d with the largest `le`
     (strictly larger to replace, so ties keep the smaller d); `new[a] = best d`;
   - return `new`. If `need` is empty return `dict(dur or {})`.

## Test `test_durations.py` (plain script with asserts, prints `ALL OK`)

1. `holds_alt((3,), {3: 2})` is False; `holds_alt((3,), {3: 2}, {3: 2})` is True; `holds_alt((3,), {3: 3}, {3: 2})`
   is False; `holds_alt((5, 3), {3: 1, 5: 3})` is True (unchanged rule for the other actions).
2. A small synthetic world, built in the test with numpy (seed 0): K = 6 actions, 5 state variables, state starts at
   5.0. Action 4 raises variable 0 by 1.0 only if action 1 was done at most 3 actions before (otherwise 0.0); every
   other action changes nothing on average. Noise N(0, 0.3) on every variable at every step. Build a history of 200
   attempts of 8 random actions each, as a list of attempts, each a list of `(s, k, y)` with `s` the state before (a
   numpy array), `k` the action, `y = s_next - s`. Use `G = np.zeros((K, 5)); G[:, 0] = 1.0` and
   `need = {4: [(1,)]}`.
   - `learn_durations(history, need, K, G)` must return `{1: 3}`.
   - `Evidence(history, need, K, G, dur={1: 3}).log_evidence()` is larger than with `dur={1: 1}`.
3. With `dur=None`, `Evidence(h, need, K, G)` gives the same `_X`, `left`, `C` as before the change: check it on the
   history of point 2 against `Evidence(..., dur={})` (both must be equal: `np.array_equal`).
4. Cache: `EvidenceCache` with `dur={1: 3}` and without the cache give equal `_X` and `left`.

Then run `python test_durations.py`, `python test_conditions.py`, `python test_evidence_cache.py`: all must pass.

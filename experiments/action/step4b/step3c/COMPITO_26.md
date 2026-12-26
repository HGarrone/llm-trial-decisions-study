# COMPITO 26 — a memory for the rows of Evidence, so that learn() does not walk the whole history again

File to change: `conditions.py`. New file: `test_evidence_cache.py`.
Make small targeted changes in `conditions.py`: do not rewrite the file, do not change any result. With `cache=None`
(the default) every function must behave exactly as today. Do not touch any other file.

## Why

`learn(history, need, ...)` builds `Evidence(history, need, ...)` several times per call, and every `Evidence` walks all
the attempts of `history` again (`walk`) and builds one feature row per step in Python. `learn` is called after every
attempt, so the same old attempts are walked again and again. For a fixed `need`, the rows of an old attempt never
change: `walk` treats every attempt on its own (its `done` and `ks` lists start empty for every attempt). So the rows
of the old attempts can be kept and only the new attempts walked.

## Changes in `conditions.py`

1. New function `need_key(need)`: returns a hashable canonical form of a need dict,
   `tuple(sorted((k, tuple(sorted(tuple(a) for a in alts))) for k, alts in need.items()))`.
   (The order of the alternatives of an action does not change `Evidence`: `in_order` uses `any`, the columns use
   `sorted(need)`.)

2. New class `EvidenceCache`:
   ```
   class EvidenceCache:
       """Rows of Evidence already built, per need, for the attempts already walked (exact: same rows)."""
       def __init__(self):
           self.entries = {}     # need_key -> dict(att=[attempt objects], rows=[...], X=[...], Y=[...], S=[...])
           self.used = set()

       def begin(self):
           """Call at the start of every learn(): drop the entries not used by the previous learn()."""
           for key in list(self.entries):
               if key not in self.used:
                   del self.entries[key]
           self.used = set()
   ```
   and a method `rows(self, history, need, K)` that returns `(rows, X, Y, S)` as four Python lists for **all the
   attempts of history**, exactly as the loop in `Evidence.__init__` builds them today:
   - `key = need_key(need)`; `self.used.add(key)`; `e = self.entries.get(key)`;
   - `done = len(history) - 1` (the last attempt may still be growing: never keep it);
   - if `e` is None, or `len(e["att"]) > done`, or any `e["att"][i] is not history[i]` for `i < len(e["att"])`:
     start a new empty entry `e = {"att": [], "rows": [], "X": [], "Y": [], "S": []}` and store it;
   - for every attempt `history[i]` with `len(e["att"]) <= i < done`: build its rows with
     `self._attempt_rows(history[i], need, K)` and append them to `e["rows"]`, `e["X"]`, `e["Y"]`, `e["S"]`; append
     the attempt object to `e["att"]`;
   - the rows of the last attempt `history[-1]` (if `history` is not empty) are built with `_attempt_rows` but not
     stored;
   - return the stored lists plus the rows of the last attempt (new lists: `e["rows"] + last_rows`, and so on).

   `_attempt_rows(self, attempt, need, K)` must give exactly the rows of today's code for that attempt:
   ```
   keys = sorted(need)
   rows, X, Y, S = [], [], [], []
   for r in walk([attempt], need):
       if r[5]:
           continue                       # recent rows are left out, as in Evidence
       k, s, y, age, ok, _ = r
       row = [1.0] + list((np.asarray(s, dtype=float) - 5.0) / 5.0)
       row += [1.0 if j == k else 0.0 for j in range(K)]
       row += [1.0 if (a == k and ok) else 0.0 for a in keys]
       rows.append(r); X.append(row); Y.append(np.asarray(y, dtype=float)); S.append(np.asarray(s, dtype=float))
   return rows, X, Y, S
   ```

3. `Evidence.__init__`: add the keyword parameter `cache=None` at the end. If `cache is None`, nothing changes. If
   `cache` is given: `self.rows, X, Y, S = cache.rows(history, need, K)` instead of
   `self.rows = [r for r in walk(history, need) if not r[5]]` and instead of the loop that builds `X`, `Y`, `S`; then go
   on exactly as today (`if not self.rows: return` must still come before using X, and `self.unit`, `self.base` must be
   set as today). Keep the arrays as today: `X = np.array(X)`, `self._X = X`, `Y = np.array(Y)`,
   `start = np.array(S)`.

4. `learn(...)`: add the keyword parameter `cache=None` at the end. If `cache` is not None, call `cache.begin()` at the
   start, and pass `cache=cache` to every `Evidence(...)` built inside `learn`. Nothing else changes.

## Test `test_evidence_cache.py` (plain script with asserts, prints `ALL OK`)

Use the helpers of `test_conditions.py` (read it: it builds a small history `h` with a function `run`, `K`, `G`, `C`);
copy what you need, do not import it (it runs its asserts on import).

1. Same Evidence: for the history `h` of `test_conditions.py` and the needs `{}`, `n1`, `n2` (built with `learn` as
   there), `Evidence(h, need, K, G)` and `Evidence(h, need, K, G, cache=EvidenceCache())` give equal `rows`
   (compare `[(r[0], r[4], r[5]) for r in ...]`), `np.array_equal` on `_X`, on `left`, on `C`, and equal `base`.
2. Same learn, growing history: start from an empty list `hist = []` and one cache `c = EvidenceCache()`; add the
   attempts of `h` one by one (`hist.append(att)`), and after each one compare
   `learn(hist, need, K, G, C)` with `learn(hist, need, K, G, C, cache=c)` (same result), then set
   `need = learn(hist, need, K, G, C, cache=c)`. Also check `ev.test(...)` values equal for a few `(k, alt)`.
3. Changed history: replace `hist[0]` with a copy of it (`hist[0] = list(hist[0])`); the cache must notice
   (identity check) and the results must still be equal.
4. `begin()`: after a `learn` with cache, `len(c.entries) >= 1`; call `c.begin()` twice in a row: the entries are gone.

Run with `python test_evidence_cache.py` and `python test_conditions.py` (both must pass).

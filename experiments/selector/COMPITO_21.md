# COMPITO 21 — write `world1_series.py` (runner of the first world, parallel)

Write ONE new file, `world1_series.py`. Do not change any other file.
Read only: `run.py` (functions `build`, `play_partner`, `permute_prior`), `world.py` (`load_effects`,
`make_partners`, `permutation`, `PermutedPartner`, `episode_setup`), `selector_policy.py` (class `SelectorPolicy`),
`learners.py` (constant `N_FEAT`), and `feas_w1.py` (a working example of the selector on this world: copy its way
of building the selector).

## Purpose

Play the first world (25 actions, 120 partners, 4 episodes per partner, action order `"partner1"`) with several
methods, in parallel processes, and save the success of every episode. Two "runs" (r = 0 and r = 1) repeat
everything with different seeds, as in `run.py`.

## Command line

```
python world1_series.py N_PARTNERS WORKERS method [method ...]
```
Example: `python world1_series.py 120 8 linucb conjecture-ucb selector`.
Methods: `linucb`, `conjecture-ucb`, `forecast-optimistic`, `conjecture-optimistic` (built by `run.build`), and
`selector`, `selector-order`, `selector-bandit` (a `SelectorPolicy` with mode `select`, `order`, `bandit`).

## Code layout

```python
"""world1_series.py: the first world (25 actions) with the selector and the methods of run.py, in parallel.
python world1_series.py N_PARTNERS WORKERS method ...  ->  results/w1_<method>.json"""
import os
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np

RULES = {"a2_wrong": -0.25, "a3_wrong": -0.25, "context_wrong": -0.25, "loss_factor": 1.0, "fade_factor": 0.6,
         "recency": [1.0, 1.0, 1.0, 1.0]}
CACHE = "results/conjecture_cache_qwen3_8b.json"


def load_cache():
    """{rounded start state tuple: conjecture matrix M0 (numpy array)} from CACHE."""

def one(job):
    """job = (method, r, i, n_partners). Play partner i (0-based) in run r; return a dict (see below)."""

def main():
    ...
if __name__ == "__main__":
    main()
```

### `one(job)`

Imports inside the function: `import run`, `from world import load_effects, make_partners, permutation,
PermutedPartner, episode_setup`, `from learners import N_FEAT`, `from selector_policy import SelectorPolicy`;
`warnings.simplefilter("ignore")`.

1. `eff = load_effects()`, `V = eff["variables"]`, `texts = [a["text"] for a in eff["actions"]]`,
   `ids0 = [a["id"] for a in eff["actions"]]`, `K = len(texts)`.
2. `partners = make_partners(eff, n_partners)`; `perm = permutation(K, "partner1", i)`;
   `pp = PermutedPartner(partners[i], perm)`; `shown = [texts[k] for k in perm]`; `ids = [ids0[k] for k in perm]`.
3. `cache = load_cache()`; the conjecturer:
   ```python
   def conj(s):
       key = tuple(round(float(x), 6) for x in s)
       return run.permute_prior(cache[key], perm), 0.0      # KeyError if missing: do not ask any LLM
   ```
4. `seed = r * 10007 + i`.
   - For `linucb`, `conjecture-ucb`, `forecast-optimistic`, `conjecture-optimistic`:
     `pol = run.build([method], seed, K, V, shown, None, conj, None)[method]`.
   - For `selector`, `selector-order`, `selector-bandit`: `mode = "select"` for `selector`, otherwise the part after
     the dash; then
     ```python
     s0 = episode_setup(eff, i, 0)[0]
     M0 = conj(s0)[0]
     pol = SelectorPolicy("selector", V, ids, shown, RULES, seed=seed, mode=mode, width=20)
     pol.mean_effect = M0[::N_FEAT]
     pol.sd[6] = 1.0
     pol.tau = pol.chance = 0.0
     ```
   - Any other method: `raise ValueError`.
5. `t0 = time.perf_counter()`; `eps = run.play_partner(pol, pp, i, eff)` (it calls `new_partner` itself);
   `wall = time.perf_counter() - t0`.
6. Return
   ```python
   {"method": method, "run": r, "partner": i,
    "succ": [int(e["success"]) for e in eps],
    "ms": [m for e in eps for m in e["ms"]],
    "obs_ms": getattr(pol, "observe_ms", None),
    "choice": getattr(pol, "choice_log", None),
    "wall_s": wall}
   ```

### `main()`

- `n_partners, workers = int(sys.argv[1]), int(sys.argv[2])`; `methods = sys.argv[3:]`.
- Jobs: `[(m, r, i, n_partners) for m in methods for r in (0, 1) for i in range(n_partners)]`.
- `with ProcessPoolExecutor(workers) as ex: results = list(ex.map(one, jobs, chunksize=4))`.
- `os.makedirs("results", exist_ok=True)`. For every method: `res` = its results in job order; write
  `results/w1_<method>.json` with `json.dump({"method": m, "n_partners": n_partners, "res": res}, fh)`; print one line:
  `f"{m}: success {100 * mean:.1f} %  act ms median {med:.2f}  {time.perf_counter() - t_start:.0f} s"`, where `mean`
  is the mean of all `succ` values and `med` the median of all `ms` values.

## Test (run it before you finish)

`python world1_series.py 3 3 linucb selector` must run without error, write `results/w1_linucb.json` and
`results/w1_selector.json`, each with 6 entries in `res` (3 partners x 2 runs), every `succ` a list of 4 values in
{0, 1}. Then delete those two test files.

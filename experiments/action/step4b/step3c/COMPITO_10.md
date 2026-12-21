# Task 10: create the file `node_learn_policy.py` (one new file, do not change any other file)

Numpy only, short docstrings, lines up to 120 characters. Imports at the top:

```python
import numpy as np
from antibandit import holds
from conditions import ages, in_order
from node_plan_policy import NodePlanPolicy
from tied_refute import pred_options
```

Purpose: the learned effects must use the SAME rule of "in order" as the nodes (`self.need`, see `node_policy.py` and
`conditions.py`). Read `tied_features` and `TiedRefutePolicy.features` / `observe` / `new_partner` in `tied_refute.py`.

## 1. Function `node_features(s, j, memory, ok, K, grid, needs_conds, fades_conds, recency, fade_factor, F)`

A copy of `tied_features` with one change: the line that computes `cat_l` becomes
`cat_l = np.where(ok, 0, np.where(level == 3, 2, 1))` (the order is given by `ok`, a bool, for every hypothesis; the
hypothesis' predecessor is not used for the order; `ok_l` is no longer needed). Everything else identical (the
context need, fades, recency, annoyance, the shape (H, 2, 8)).

## 2. Class `NodeLearnPolicy(NodePlanPolicy)` — no `__init__`

- `features(self, s, k)`: if `k in self.need`: `ok = in_order(k, ages(self.done), self.need)` and return
  `node_features(s, k, self.memory, ok, self.K, self.grid, self.needs_conds, self.fades_conds, self.recency,
  self.fade_factor, self.F)`; else return `super().features(s, k)`.
  (When `observe` runs, `self.done` still holds the actions BEFORE k: `NodePolicy.observe` adds k after.)
- `replay(self)`: recompute the belief from the prior with every recorded step and the current `self.need`:
  `self.new_partner()`; then for every attempt in `self.history` (a list of steps `(s, k, y)`), in order: set
  `self.memory = (-1, (), False)` and `self.done = ()`; for every step: `ok = in_order(k, ages(self.done), self.need)`,
  `X = self.features(s, k)`, `self.belief.observe(k, X, y)`,
  `pred, level, _, _ = self.rules_of(k, self.belief.map_index(k))`, `self.memory = self.advance(self.memory, k, pred,
  level)`, `self.done = (((k, ok),) + self.done)[:4]`. At the end `self.memory = (-1, (), False)` and `self.done = ()`.
- `start_episode(self, s, goal)`: `old = {k: list(v) for k, v in self.need.items()}`; call
  `super().start_episode(s, goal)`; if `self.need != old`: `self.replay()`, then `self.believe()` and
  `self.raise_links()` (they raise the belief in the packets and the nodes again, after the replay); finally
  `self.memory = (-1, (), False)`, `self.done = ()`, `self.nqueue = []`.

Run `python test_node_learn_policy.py` when you are done: it must print "ok". Do not change the test.

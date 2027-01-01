# COMPITO 39 — a selector that reviews its own graph after the first round (new file graph_review_selector.py)

Write a NEW file `graph_review_selector.py` and a NEW test file `test_graph_review_selector.py`. Do not change any
other file.

## Idea
The selector plays as always. After `review_at` attempts it builds, once, a graph of conditions from ALL its
attempts (labels "did the step work" given in hindsight), reviews it (errors, unexplored pairs), and in the next
attempts corrects the actions of whatever arm plays: if an action needs a preparation that was not done, the
preparation is done first. Every `refresh` attempts the labels and the graph are updated. Optionally it also probes
unexplored pairs. Before `review_at` it must behave EXACTLY like `SelectorPolicy`.

## Existing code to use (import it, do not copy it)
- `selector_policy_n.SelectorPolicy`: the base class. Its `__init__(self, name, variables, ids, texts, rules, ...)`,
  `new_partner()`, `start_episode(s, goal)`, `act(s, goal)`, `observe(s, k, s_next, goal)`. `self.K` is the number of
  actions; `self.ids` (the action names) and `self.arms["order"].expected()` (believed effects, shape (K, 5)) exist.
  `self.arms` is a dict of arms; an arm may have a list attribute `queue` or `nqueue` (planned next actions).
- `graph_review.hindsight_labels(atts, ids, model, init_labels=None)` -> `(series_model, labels)`;
  `graph_review.review(atts, labels, rules, K)` -> report dict; `graph_review.probe_list(report, max_probes)`.
- `subtask_graph.fit_rules(atts, G, K, labels=labels)` -> rules; `subtask_graph.rules_to_need(rules)` -> `(need, dur)`;
  `subtask_graph.model_labels(attempt_named, model)` -> labels of one attempt given as `(s, name, y)`.
- `node_policy.guard(k, need, done, dur)` -> list of actions to do, ending with k (just `[k]` if nothing is missing).
  `done` is a tuple of `(action, ok)` of the current attempt, most recent first.

## The class `GraphReviewSelector(SelectorPolicy)`
`__init__(self, *args, review_at=100, refresh=10, probes=False, max_probes=10, effect_model="_effect_model.pkl",
**kwargs)`: call `super().__init__(*args, **kwargs)` first; store the options;
`self.effect_model = pickle.load(open(effect_model, "rb")) if effect_model else {}`; then call `self._reset_graph()`.

`_reset_graph(self)`: set `self.g_hist = []`, `self.g_labels = None`, `self.g_model = None`, `self.g_need = {}`,
`self.g_dur = {}`, `self.g_report = None`, `self.g_probes = []`, `self.g_queue = []`, `self.g_done = ()`,
`self.review_log = []`, `self.guard_used = 0`, `self.probes_used = 0`.

`new_partner(self)`: `super().new_partner()` then `self._reset_graph()`.

`start_episode(self, s, goal)`:
1. `super().start_episode(s, goal)`.
2. `self.g_hist.append([])`, `self.g_done = ()`, `self.g_queue = []`.
3. `n = len(self.g_hist) - 1` (finished attempts). If `n >= self.review_at` and `(n - self.review_at) %
   self.refresh == 0`: `self.build_graph(n)`.
4. If `self.probes` and `self.g_probes` is not empty: `self.g_queue = list(self.g_probes.pop(0))`,
   `self.probes_used += 1`.

`build_graph(self, n)`:
1. `atts = [a for a in self.g_hist[:-1] if a]`.
2. Labels: if `self.g_labels is None`: `init = None`, `model = self.effect_model`. Else `model = self.g_model` and
   `init = self.g_labels + [model_labels([(st, self.ids[int(k)], y) for (st, k, y) in a], self.g_model) for a in
   atts[len(self.g_labels):]]`.
   Then `self.g_model, self.g_labels = hindsight_labels(atts, self.ids, model, init_labels=init)`.
3. `rules = fit_rules(atts, self.arms["order"].expected(), self.K, labels=self.g_labels)`;
   `self.g_need, self.g_dur = rules_to_need(rules)`.
4. If `self.g_report is None` (first time only): `self.g_report = review(atts, self.g_labels, rules, self.K)` and
   `self.g_probes = probe_list(self.g_report, self.max_probes)`.
5. Append to `self.review_log` a dict with: `"attempt": n`, `"need": {ids[k]: [[ids[a] for a in alt] for alt in
   alts]}`, `"dur": {ids[a]: int(j)}`, `"n_rules": len(rules)`, and, at the first build only, also `"acts": [[int(k)
   for (_, k, _) in a] for a in atts]`, `"labels": self.g_labels` (copied as lists of ints), `"report":` the report
   with the pairs as lists and the loops' `seq` as lists (so it can be saved as JSON), `"probes":` the names
   `[[ids[a], ids[b]] ...]` of `self.g_probes`.

`act(self, s, goal)`:
1. If `self.g_queue`: return `int(self.g_queue.pop(0))`.
2. `a = super().act(s, goal)`.
3. If `a in self.g_need`: `seq = guard(a, self.g_need, self.g_done, self.g_dur)`; if `len(seq) > 1`:
   `self.guard_used += 1`, `self.g_queue = [int(x) for x in seq[1:]]`, empty the `queue` / `nqueue` of the arm that
   plays (`self.arms[self.current]`, only the attributes it has), return `int(seq[0])`.
4. Return `int(a)`.

`observe(self, s, k, s_next, goal)`:
1. `super().observe(s, k, s_next, goal)`.
2. `y = np.asarray(s_next, float) - np.asarray(s, float)`; append `(np.asarray(s, float).copy(), int(k), y)` to
   `self.g_hist[-1]`.
3. `ok = 1` if `self.g_model is None`, else the last label of `model_labels([(st, self.ids[int(kk)], yy) for (st, kk,
   yy) in self.g_hist[-1]], self.g_model)`. Then `self.g_done = ((int(k), int(ok)),) + self.g_done`.

## Test (test_graph_review_selector.py)
Copy from `test_selector_policy_n.py` (do not import it) the constants `V`, `rules`, `K`, `goal`, `G` and the helpers
`step` and `attempt`, and write `make(cls, seed=3, **kw)` like its `make_n` but building `cls("x", V, list("abcdefg"),
list("abcdefg"), rules, seed=seed, mode="select", arms=("order", "bandit"), **kw)`.
1. Identity: `p0 = make(SelectorPolicy)` and `p1 = make(GraphReviewSelector, review_at=1000, effect_model=None)`;
   play 15 attempts each with `rng = np.random.default_rng(5)` (a separate rng for each policy, same seed); the
   lists of actions must be identical.
2. Review: `p = make(GraphReviewSelector, review_at=6, refresh=3, probes=True, effect_model=None)`; play 14 attempts
   with `np.random.default_rng(7)`; check `len(p.review_log) == 3` (built at attempts 6, 9, 12), that
   `p.review_log[0]` has the keys `"acts"`, `"labels"`, `"report"`, `"probes"`, that `p.review_log[1]` has no
   `"acts"`, that `json.dumps(p.review_log)` works, and that `p.guard_used >= 0` and `p.probes_used <=
   p.max_probes`.
Print "OK" at the end. Run `python test_graph_review_selector.py` and `python test_selector_policy_n.py`.

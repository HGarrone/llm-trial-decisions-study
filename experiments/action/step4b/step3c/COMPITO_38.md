# COMPITO 38 — review of the learned graph: hindsight labels and error detection (new file graph_review.py)

Write a NEW file `graph_review.py` and a NEW test file `test_graph_review.py`. Do not change any other file.

## Data formats
- An attempt is a list of steps `(s, k, y)`: `s` state before (numpy array of 5 floats), `k` action index (int),
  `y` observed change (numpy array of 5 floats). `atts` is a list of attempts.
- `ids` is the list of action names; `ids[k]` is the name of action `k`.
- `labels` is one list of 0/1 per attempt, same length as the attempt (1 = the step worked).
- `rules` is the output of `subtask_graph.fit_rules`: dict `{k: [alternative, ...]}`; an alternative is a tuple of
  literals `(a, j)` ("action a done and worked within the last j steps").

## Existing code to use (file subtask_graph.py, already written; import it, do not copy it)
- `model_labels(attempt_named, model)`: labels of one attempt given as a list of `(s, name, y)`.
- `train_effects(data, init_labels, n_iter=8)`: returns `(model, labels)`; `data` is a list of attempts of
  `(s, name, y)`.
- `rule_holds(alt_list, recent)`: `recent` is the list of `(action, ok)` of the previous steps, most recent first;
  an empty or None `alt_list` is True.

## Functions to write
1. `hindsight_labels(atts, ids, model, init_labels=None, n_iter=8)`
   Convert every attempt to `(s, ids[int(k)], y)`. If `init_labels` is None, start from
   `model_labels(attempt, model)` of every attempt, else from `init_labels`. Return
   `train_effects(named, start, n_iter=n_iter)` (the pair `(series_model, labels)`).

2. `find_loops(atts, labels, max_len=3, min_rep=2)`
   For every attempt `i` with actions `acts`: scan `t` from 0. At each `t`, for `L` in 1..max_len (smallest first),
   count `r`, the number of consecutive copies of `acts[t:t+L]` starting at `t` (a copy needs all its L actions).
   If `r >= min_rep` and every label of the steps `t .. t+L*r-1` is 0, append
   `{"attempt": i, "start": t, "seq": tuple(acts[t:t+L]), "reps": r}`, move `t` to `t + L*r` and stop trying other
   L at that t. Otherwise, after trying all L, move `t` to `t + 1`. Return the list.

3. `review(atts, labels, rules, K, W=4, min_unexplained=3)` returns a dict:
   - `"worked"`: dict `{k: n}` of steps of action k with label 1 (only actions with n > 0).
   - `"explained"`: `{k: n}` of steps with label 0 where `k in rules` and `rule_holds(rules[k], recent)` is False
     (`recent` = `[(acts[i], lab[i]) for i in range(t-1, -1, -1)]`).
   - `"unexplained"`: `{k: n}` of steps with label 0 not counted as explained.
   - `"logic"`: `{"rules": number of actions in rules, "or": number of actions with 2 or more alternatives,
     "and": number of alternatives (over all actions) with 2 or more literals}`.
   - `"tried"`: sorted list of pairs `(a, b)` such that in some attempt action `b` is at step `t`, action `a` is at a
     step `i` with `t-W <= i <= t-1`, `labels[i] == 1` and `a != b`.
   - `"unexplored"`: list of pairs `(a, b)` with `unexplained[b] >= min_unexplained`, `a` in `range(K)`, `a != b`,
     `(a, b)` not in tried; ordered by `-unexplained[b]`, then `b`, then `a`.
   - `"loops"`: `find_loops(atts, labels)`.
   All keys of the dicts and all numbers in pairs must be plain Python ints.

4. `probe_list(report, max_probes=10)`: the first `max_probes` pairs of `report["unexplored"]`, as lists `[a, b]`.

## Test (test_graph_review.py)
Use `z = np.zeros(5)`. Build `atts = [[(z,0,z),(z,1,z),(z,2,z),(z,2,z),(z,2,z)], [(z,3,z),(z,2,z)]]`,
`labels = [[1,1,0,0,0],[0,0]]`, `rules = {2: [((1, 1),)]}`, `K = 4`. With `rep = review(atts, labels, rules, K,
min_unexplained=1)` check:
- `rep["worked"] == {0: 1, 1: 1}`; `rep["explained"] == {2: 3}`; `rep["unexplained"] == {2: 1}`;
- `rep["logic"] == {"rules": 1, "or": 0, "and": 0}`;
- `rep["tried"] == [(0, 1), (0, 2), (1, 2)]`; `rep["unexplored"] == [(3, 2)]`;
- `rep["loops"] == [{"attempt": 0, "start": 2, "seq": (2,), "reps": 3}]`;
- `probe_list(rep) == [[3, 2]]`.
Then `hindsight_labels`: with `rng = np.random.default_rng(0)`, 12 attempts of 6 steps each with
`s = rng.uniform(0, 10, 5)`, `k = int(rng.integers(0, 3))`, `y = rng.normal(0, 1, 5)`, `ids = ["a", "b", "c"]`,
`model = {}`: check that the returned labels have 12 lists of length 6 with values in {0, 1} and that the returned
model is a dict. Print "OK" at the end.

Run `python test_graph_review.py`.

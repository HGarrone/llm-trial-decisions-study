# COMPITO 36 — external labels in fit_rules, and rules in the format of the nodes (subtask_graph.py)

File to change: `subtask_graph.py` only. Small targeted changes, do not rewrite the file; add tests at the end of
`test_subtask_graph.py` without changing the existing ones.

1. `fit_rules(..., labels=None)`: new keyword parameter at the end. When `labels` is given (a list with one list of
   0/1 per attempt, same length as the attempt), use `labels[i]` for attempt i instead of `step_labels(attempt, G)`.
   With `labels=None` nothing changes.

2. New function `rules_to_need(rules)`: turns the output of `fit_rules` (pairs off: every literal is `(a, j)`) into
   `(need, dur)`, the format of the nodes:
   - for every action k and every alternative of k: drop the literals whose action is k itself; if nothing is left,
     action k works without preconditions: k gets no entry (and stop looking at its other alternatives);
   - otherwise the alternative becomes a tuple of actions ordered by j from the largest to the smallest (ties: by
     action index), so the last action is the one with the smallest j;
   - `need[k]` is the list of these tuples, without repeats, in the order found;
   - `dur[a]` for the last action a of every alternative: the largest j with which it appears as a last action.
   - Returns `(need, dur)` (two dicts; ints as plain Python ints).

## Tests
- `rules_to_need({3: [((1, 2),)], 4: [((0, 1),), ((2, 3), (1, 1))]})` returns
  `({3: [(1,)], 4: [(0,), (2, 1)]}, {1: 2, 0: 1})` (for 4: second alternative ordered 2 (j=3) then 1 (j=1); dur of 1 is
  max(2, 1) = 2).
- `rules_to_need({5: [((5, 1),)]})` returns `({}, {})`.
- `fit_rules` with `labels` equal to the labels it would compute itself gives the same result as without `labels`
  (use the synthetic history of the first test).

Run `python test_subtask_graph.py`.

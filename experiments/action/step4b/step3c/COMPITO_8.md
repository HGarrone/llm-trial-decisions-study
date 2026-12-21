# Task 8: create the file `node_policy.py` (one new file, do not change any other file)

Numpy only, short docstrings, lines up to 120 characters. Imports at the top:

```python
import numpy as np
from conditions import ages, in_order, learn, route
from packet_policy import PacketPolicy
from tied_refute import tied_pred
from world import goal_distance
```

Words: an **alternative** is a tuple of 1 or 2 action indices `(p,)` or `(q, p)`; `need` is a dict action -> list of
alternatives (see `conditions.py`, already written and tested: use its functions, do not rewrite them).
A **guess** is a list of conditions, each a dict `{"name": str, "from": [action ids], "to": [action ids]}`: the actions in
"from" produce the condition, the actions in "to" need it. `ids` is the list of action ids (strings); the index of an id
in `ids` is the action number. Ids not in `ids` are ignored.

## Three module-level functions

1. `guess_candidates(guess, ids)` -> sorted list of unique `(k, alt)`:
   - single: for every condition, every b in "to" and every a in "from" with a != b: `(index(b), (index(a),))`;
   - double: for every action b that is in the "to" of two different conditions c1, c2 (c1 before c2 in the list): for every
     q in c1["from"] and p in c2["from"] with q, p, b all different: both `(index(b), (index(q), index(p)))` and
     `(index(b), (index(p), index(q)))`.
2. `guess_need(cands)` -> dict: only the single candidates, `need[k]` = list of their alternatives in the order of `cands`.
3. `guard(k, need, done)` -> list of actions: `r = route(k, need, ages(done))`; return `r + [k]` if r is not None, else `[k]`.
   `done` is a tuple of `(action, in_order)`, most recent first.

## The class `NodePolicy(PacketPolicy)`

`__init__(self, *args, conditions=None, guess_index=0, start="empty", **kwargs)`: call `super().__init__(*args, **kwargs)`;
`self.cand = guess_candidates(conditions["guesses"][guess_index], self.ids)` if conditions is given, else `[]`;
`self.need = guess_need(self.cand) if start == "guess" else {}`; `self.done = ()`; `self.nqueue = []`; `self.need_log = []`.

- `start_episode(self, s, goal)`: call `super().start_episode(s, goal)`. Then, if `len(self.history) > 1`:
  `new = learn(self.history, self.need, self.K, self.expected(), self.cand, z_link=self.z_link)`; if `new != self.need`
  append `{"attempt": len(self.history) - 1, "need": {self.ids[k]: [[self.ids[a] for a in alt] for alt in alts]
  for k, alts in new.items()}}` to `self.need_log` and set `self.need = new`. Then call `self.raise_links()`.
  Finally `self.done = ()` and `self.nqueue = []`.
- `raise_link(self, a, b)`: the same as the body of the loop of `PacketPolicy.believe` for a packet ending with `a, b`
  with `level = 2` (find `x` with `tied_pred(self.K, b, l) == (a, 2)`, then raise the posterior mass of `self.li == x`
  to `self.trust` in `self.belief.logpriors[b]` and `self.belief.score[b]`). If no x is found, do nothing.
- `raise_links(self)`: `raise_link(alt[-1], k)` for every k and every alt of `self.need[k]`.
- `act(self, s, goal)`:
  - if `self.exploring and self.wrong < self.max_wrong`: return `super().act(s, goal)` (packet exploration, unchanged);
  - if `self.nqueue`: return `int(self.nqueue.pop(0))`;
  - else `k = super().act(s, goal)`; `seq = guard(k, self.need, self.done)`; `self.nqueue = seq[1:]`; return `int(seq[0])`.
- `observe(self, s, k, s_next, goal)`: compute `ok = in_order(int(k), ages(self.done), self.need)` BEFORE anything else, then
  call `super().observe(s, k, s_next, goal)`, then `self.done = ((int(k), ok),) + self.done`. If
  `goal_distance(s_next, goal, self.variables) - goal_distance(s, goal, self.variables) > self.margin`: `self.nqueue = []`.

Run `python test_node_policy.py` when you are done: it must print "ok". Do not change the test.

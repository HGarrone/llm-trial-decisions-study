# Task 9: create the file `node_plan_policy.py` (one new file, do not change any other file)

Numpy only, short docstrings, lines up to 120 characters. Imports at the top:

```python
import numpy as np
from antibandit import holds
from conditions import ages, in_order
from node_policy import NodePolicy
from packet_policy import PacketPolicy
from tied_refute import TiedRefutePolicy, tied_category
from world import goal_distance
```

`NodePolicy` (in `node_policy.py`) learns `self.need`: a dict action -> list of alternatives (tuples of action indices);
`in_order(k, ages(done), need)` says whether action k is in order after the actions `done` (a tuple of `(action, ok)`, most
recent first). `TiedRefutePolicy.act` and `TiedRefutePolicy.change` (in `tied_refute.py`) plan with a beam search: read
them first, the new code is a copy of them with the changes below.

## The class `NodePlanPolicy(NodePolicy)` — only two methods, no `__init__`

1. `node_change(self, s, j, memory, done, rule, w, g)`: like `TiedRefutePolicy.change`, but the category `cat` is:
   - `pred, level, need, fade = rule`;
   - `3` if `need is not None and not holds(s, need)`;
   - else, if `j in self.need`: `0` if `in_order(j, ages(done), self.need)`, else `2` if `level == 3`, else `1`;
   - else `tied_category(s, memory, pred, level, need)`.
   Then exactly as in `change`: `ff = self.fade_factor if cat != 3 and fade is not None and holds(s, fade) else 1.0`,
   `m = self.recency[memory[1].index(j)] if j in memory[1] else 1.0`, `annoy = 1.0 if memory[1][:1] == (j,) else 0.0`,
   return `w[0] + (s - 5) / 5 @ w[1:6] + self.F[cat][g] * ff * m * w[6] + annoy * w[7]`.

2. `act(self, s, goal)`:
   - if `self.exploring and self.wrong < self.max_wrong`: return `PacketPolicy.act(self, s, goal)`;
   - if not `self.need`: return `TiedRefutePolicy.act(self, s, goal)`;
   - else the same code as `TiedRefutePolicy.act` (same sampling of `rules`, `ws`, `gs`; same beam, depth, width, sorting,
     early return when the distance is 0, same `best`), with two changes:
     - every beam item also carries `done`: the beam starts as `[(np.asarray(s, float), self.memory, self.done, None)]`;
     - a child is computed with `self.node_change(state, j, mem, done, rules[j], ws[j], gs[j])`, and carries
       `self.advance(mem, j, rules[j][0], rules[j][1])` and
       `(((j, in_order(j, ages(done), self.need)),) + done)[:4]`.

Run `python test_node_plan_policy.py` when you are done: it must print "ok". Do not change the test.

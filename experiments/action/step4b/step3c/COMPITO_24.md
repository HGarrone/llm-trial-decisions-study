# COMPITO 24 — nodes: do not repeat an action that changed nothing

Change ONLY `node_learn_policy.py`, with small targeted edits: add to the class `NodeLearnPolicy`, do not change
`node_features` or the existing methods' logic.

Some worlds (PAI-Society) give back exactly the same state when an action does nothing (e.g. going to the prize while
the door is closed); the planner then chooses that action again and again. New option `avoid_noop=False`:

```python
def __init__(self, *args, avoid_noop=False, **kwargs):
    super().__init__(*args, **kwargs)
    self.avoid_noop = avoid_noop
    self.noop = set()               # actions that left the state unchanged since the last change
    self.noop_avoided = 0           # how many times an action was replaced
    self.noop_rng = np.random.default_rng(kwargs.get("seed", 0) + 3)
```

- `start_episode(s, goal)`: keep the existing body; at its end add `self.noop = set()`.
- New `act(self, s, goal)`: `a = int(super().act(s, goal))`; if `self.avoid_noop` and `a in self.noop`:
  `others = [j for j in range(self.K) if j not in self.noop]`; if `others` is not empty, `a = int(self.noop_rng.choice(others))`,
  `self.nqueue = []`, `self.noop_avoided += 1`. Return `a`.
- New `observe(self, s, k, s_next, goal)`: call `super().observe(s, k, s_next, goal)`; then, if `self.avoid_noop`:
  if `np.allclose(np.asarray(s, float), np.asarray(s_next, float), atol=1e-9)`: `self.noop.add(int(k))`, else
  `self.noop = set()`.

With `avoid_noop=False` nothing must change (do not touch the rng or the queue).

## Test: append to `test_node_learn_policy.py` (keep the existing lines and the final print)

Before the final `print("ok")`, build a `NodeLearnPolicy` like `make_n` in `test_selector_policy_n.py` builds its
selector (same V, rules, ids = list("abcdefg"), texts, G; `tau = chance = 0.0`, `mean_effect = G`, `sd[6] = 1.0`,
`new_partner()`), with `seed=3`, `conditions={"guesses": [[{"name": "u", "from": ["a"], "to": ["c"]}]]}`,
`raise_double=False`, `avoid_noop=True`; then `p.start_episode(np.full(5, 3.0), goal)` and check:

1. `p.observe(s, 2, s.copy(), goal)` puts 2 in `p.noop`; `p.observe(s, 3, s + 1, goal)` empties it.
2. Replace the planner for a moment: `import node_plan_policy; orig = node_plan_policy.NodePlanPolicy.act;
   node_plan_policy.NodePlanPolicy.act = lambda self, s, g: 2`; set `p.noop = set(range(7)) - {5}`; `p.act(s, goal)`
   returns 5 and `p.noop_avoided == 1`; with `p.noop = {1}` it returns 2. Restore `orig` afterwards.
3. With `avoid_noop=False` (another policy built the same way), after `observe(s, 2, s.copy(), goal)` `noop` stays empty.

Run `python test_node_learn_policy.py`; it must print ok.

# COMPITO 37 — the nodes learn their conditions from the learned AND/OR graph (node_policy.py)

File to change: `node_policy.py` only. Small targeted changes, do not rewrite the file. With the new option off
(`graph_model=None`, the default) the behaviour must be exactly as today.

## Existing code to use (file subtask_graph.py, already written)
- `model_labels(attempt_named, model)`: labels (0/1) of the steps of one attempt given as `(s, name, y)`.
- `fit_rules(history, G, K, labels=...)`: the AND/OR rules of the actions, from the attempts and their labels.
- `rules_to_need(rules)`: returns `(need, dur)` in the format of the nodes.

## Changes
1. Imports: `import pickle` and `from subtask_graph import fit_rules, model_labels, rules_to_need`.
2. `__init__`: new keyword parameter `graph_model=None` after `raise_double=True`. Store
   `self.graph_effects = pickle.load(open(graph_model, "rb")) if graph_model else None` and `self.dur = {}`.
3. `start_episode`: inside `if len(self.history) > 1:`, replace the line `new = learn(...)` (both lines of the call)
   by:
   ```
   if self.graph_effects is not None:
       atts = [a for a in self.history if a]
       named = [[(st, self.ids[int(k)], y) for (st, k, y) in a] for a in atts]
       labels = [model_labels(a, self.graph_effects) for a in named]
       new, self.dur = rules_to_need(fit_rules(atts, self.expected(), self.K, labels=labels))
   else:
       new = learn(self.history, self.need, self.K, self.expected(), self.cand, z_link=self.z_link,
                   cache=self.ev_cache)
   ```
   The rest of `start_episode` stays as it is.

## Test
Add at the end of `test_node_policy_opts.py` (do not change its tests): build a policy with the helper of that file
and `graph_model=None`; check `p.graph_effects is None` and `p.dur == {}`. Then write a tiny model with
`pickle.dump({}, open("_tiny_model.pkl", "wb"))`, build a policy with `graph_model="_tiny_model.pkl"`, play two
attempts with the helper `attempt(...)` of that file (it calls `start_episode`), and check that `p.need` is a dict and
`p.dur` is a dict. Remove `_tiny_model.pkl` at the end with `os.remove`.

Run `python test_node_policy_opts.py` and `python test_node_policy.py`.

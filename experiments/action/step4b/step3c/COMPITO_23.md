# COMPITO 23 — nodes: candidates from all the LLM's answers and from the packets found

Change ONLY `node_policy.py`, with small targeted edits: do not rewrite the file, do not change anything else in it.

## 1. All answers of the LLM (`guess_index="all"`)

`NodePolicy.__init__` has `guess_index=0`. Today:
`self.cand = guess_candidates(conditions["guesses"][guess_index], self.ids) if conditions is not None else []`.
New behaviour: if `guess_index == "all"`, `self.cand` is the sorted list of the UNION of
`guess_candidates(g, self.ids)` over every `g` in `conditions["guesses"]`. Any integer keeps today's behaviour exactly.

## 2. Candidates proposed by the packets (`from_packets=False`)

Add the keyword argument `from_packets=False` to `NodePolicy.__init__` (store it as `self.from_packets`) and
`self.packet_cand_log = []`.

Add the method:

```python
def add_packet_candidates(self):
    """Every consecutive pair (a, b) of every packet in self.packets becomes the single candidate (b, (a,))
    if it is not already in self.cand; self.cand stays a sorted list without repeats. Returns the list of the
    candidates added (as tuples)."""
```

`self.packets` is a set of tuples of action indices, e.g. `{(0, 1, 2)}` gives the candidates `(1, (0,))` and
`(2, (1,))`. When something was added, append `{"attempt": len(self.history) - 1, "added": [[self.ids[b], self.ids[a]] ...]}`
to `self.packet_cand_log`.

In `NodePolicy.start_episode`, right after `super().start_episode(s, goal)` and before the `if len(self.history) > 1:`
block, add: `if self.from_packets: self.add_packet_candidates()`.

With `from_packets=False` and an integer `guess_index` nothing must change.

## Test: write `test_node_policy_opts.py`

Build the policies like `make_n` in `test_selector_policy_n.py` builds its selector (same V, rules, ids, texts, goal,
G; `p.tau = p.chance = 0.0`, `p.mean_effect = G`, `p.sd[6] = 1.0`, `p.new_partner()`), but with
`NodePolicy("x", V, ids, texts, rules, seed=3, conditions=C, ...)` where
`C = {"guesses": [[{"name": "u", "from": ["a"], "to": ["c"]}], [{"name": "v", "from": ["b"], "to": ["d"]}]]}`.

Check:
1. `guess_index=0`: `p.cand == guess_candidates(C["guesses"][0], ids)`.
2. `guess_index="all"`: `p.cand == sorted(set(guess_candidates(C["guesses"][0], ids)) | set(guess_candidates(C["guesses"][1], ids)))`.
3. `from_packets=True`: set `p.packets = {(0, 4, 5)}`, call `p.add_packet_candidates()`: it returns
   `[(4, (0,)), (5, (4,))]` (in sorted order), both are now in `p.cand`, `p.cand` is sorted, and a second call returns `[]`.
4. With `from_packets=False` play 5 short attempts (like `attempt()` in `test_selector_policy_n.py`) with two
   policies built the same way (one with `from_packets=False` explicitly, one without the argument): same actions.

Print `OK`. Run `python test_node_policy_opts.py` and `python test_node_policy.py`.

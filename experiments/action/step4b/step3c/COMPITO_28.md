# COMPITO 28 — the nodes learn how long a condition lasts (node_policy.py)

File to change: `node_policy.py`. Make small targeted changes: do not rewrite the file. With the new option off
(`learn_duration=False`, the default) the behaviour must be exactly as today. Do not touch any other file.

`conditions.py` now has (already done, do not change it): `holds_alt(alt, age, dur=None)`,
`in_order(k, age, need, dur=None)`, `route(k, need, age, depth=4, dur=None)`, `learn(..., dur=None)` and
`learn_durations(history, need, K, G, dur=None, max_d=4, cache=None)` which returns a dict `{action: duration}`.
`dur` maps a preparation action to how many actions its condition lasts (missing: 1).

## Changes in `node_policy.py`

1. Import `learn_durations` from `conditions` (add it to the existing `from conditions import ...` line).
2. `guard(k, need, done, dur=None)`: pass `dur=dur` to `route`.
3. `NodePolicy.__init__`: new keyword parameter `learn_duration=False` (put it after `consistent_learn=False`). Store
   `self.learn_duration = learn_duration`, `self.dur = {}`, `self.dur_log = []`.
4. `start_episode`: today, inside `if len(self.history) > 1:`, it calls `learn(...)`, updates `self.need` and
   `need_log`, then calls `self.raise_links()`. Change it to:
   - pass `dur=self.dur` to the `learn(...)` call (keep `cache=self.ev_cache, consistent=self.consistent_learn`);
   - after the need is updated and before `self.raise_links()`: if `self.learn_duration`:
     `new_dur = learn_durations(self.history, self.need, self.K, self.expected(), self.dur, cache=self.ev_cache)`;
     if `new_dur != self.dur`: append
     `{"attempt": len(self.history) - 1, "dur": {self.ids[a]: d for a, d in sorted(new_dur.items())}}` to
     `self.dur_log` and set `self.dur = new_dur`.
5. Where the guard is used (`seq = guard(k, self.need, self.done) if self.use_guard else [k]`), pass `self.dur` as the
   fourth argument.
6. `observe`: `ok = in_order(int(k), ages(self.done), self.need)` becomes
   `ok = in_order(int(k), ages(self.done), self.need, self.dur)`.

Nothing else changes. Check that the file still imports: `python -c "import node_policy"`, and run
`python test_node_policy.py` and `python test_node_policy_opts.py` (both must pass).

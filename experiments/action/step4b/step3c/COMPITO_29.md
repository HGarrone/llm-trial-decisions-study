# COMPITO 29 — trials that wait on purpose, to learn how long a condition lasts (node_policy.py)

File to change: `node_policy.py`. Make small targeted changes: do not rewrite the file. With the new option off
(`wait_probes=False`, the default) the behaviour must be exactly as today. Do not touch any other file.

## Why

The nodes learn a duration `self.dur[a]` for each preparation action `a` (how many actions its condition lasts), but
the planner always does the preparation just before the action that needs it, so the trials almost never show what
happens when the preparation came 2, 3 or 4 actions earlier. A *waiting trial* does it on purpose: the preparation,
then 1–3 neutral actions, then the action.

## What exists (read it in `node_policy.py`)

- `guard(k, need, done, dur=None)`: the list of actions to do so that k can be done in order, ending with k.
- `NodePolicy.__init__` has `learn_duration`, `self.dur`, `self.dur_log`; `self.need` is a dict
  `{k: [alt, ...]}`, each alt a tuple of actions; `self.nqueue` is the queue of actions that `act` follows
  (`if self.nqueue: return int(self.nqueue.pop(0))`), except when packets are exploring.
- `start_episode` learns the need and, with `learn_duration`, the durations (`learn_durations(...)`).
- `observe` empties `self.nqueue` when the goal distance grows by more than `self.margin`.
- `learn_durations(history, need, K, G, dur=None, max_d=4, cache=None, min_log_bf=0.0)` in `conditions.py`
  (already done: a duration above 1 is kept only if its log evidence beats d = 1 by at least `min_log_bf`).

## Changes in `node_policy.py`

1. `__init__`: new keyword parameters after `learn_duration=False`:
   `wait_probes=False, probe_every=4, probe_max=6, probe_gaps=(1, 2, 3), dur_bf=1.0`. Store them with the same names
   (store `probe_gaps` as a tuple). Also: `self.probing = False`, `self.probe_count = {}`, `self.probe_log = []`,
   `self.probe_rng = np.random.default_rng(kwargs.get("seed", 0) + 5)`.
   (`kwargs` is the dict of the other keyword arguments of `__init__`, which already exists.)
2. `start_episode`: pass `min_log_bf=float(np.log(self.dur_bf))` to `learn_durations(...)`. Then, at the end of
   `start_episode` (after `self.nqueue = []`), add:
   ```
   self.probing = False
   if self.learn_duration and self.wait_probes and len(self.history) > 1 \
           and (len(self.history) - 1) % self.probe_every == 0:
       self.start_probe()
   ```
3. New method `start_probe(self)`:
   - `preps = {alt[-1] for alts in self.need.values() for alt in alts}`;
   - targets: every `(k, alt[-1])` for `k in sorted(self.need)` and `alt in self.need[k]` with `len(alt) == 1` and
     `self.probe_count.get(alt[0], 0) < self.probe_max`; if none, return None;
   - choose the target with the smallest `self.probe_count.get(a, 0)` (ties: the first in that order);
   - `n = self.probe_count.get(a, 0)`; `g = self.probe_gaps[n % len(self.probe_gaps)]`;
   - neutral actions: `pool = [j for j in range(self.K) if j not in (a, k) and j not in self.need and j not in preps]`;
     if `len(pool) < g`, return None;
   - `fill = [int(j) for j in self.probe_rng.choice(pool, size=g, replace=False)]`;
   - `seq = guard(a, self.need, (), self.dur) + fill + [k]`;
   - `self.nqueue = [int(j) for j in seq]`; `self.probing = True`; `self.probe_count[a] = n + 1`;
     append `{"attempt": len(self.history) - 1, "prep": self.ids[a], "action": self.ids[k], "gap": g}` to
     `self.probe_log`; return `seq`.
4. `act`: when the action is taken from `self.nqueue` and the queue becomes empty after the pop, set
   `self.probing = False`.
5. `observe`: do not empty `self.nqueue` on a big regression while `self.probing` is True (keep the rule as it is
   otherwise).

## Test (add to the end of `test_node_policy_opts.py`, do not change its existing tests)

Build a policy as the existing tests of that file do, with `learn_duration=True, wait_probes=True`; set by hand
`p.need = {4: [(1,)]}`, `p.history = [[], []]` (so that a probe may start), then call `p.start_probe()`:
- it returns a list that starts with the guard of action 1 (ends with 1 before the fillers), then 1–3 fillers none
  of which is 1, 4 or a key of `p.need`, then 4;
- `p.probing` is True, `p.probe_count[1] == 1`, `p.nqueue` equals the returned list, `len(p.probe_log) == 1`;
- calling it `probe_max` times in total makes the next call return None.
With `wait_probes=False` (default) the existing tests of the file must still pass unchanged.

Run `python test_node_policy_opts.py`, `python test_node_policy.py`, `python test_node_learn_policy.py`.

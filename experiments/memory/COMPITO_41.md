# COMPITO 41 — memory of similar cases for the selector: case prior and ready packets (selector_policy_n.py)

File to change: `selector_policy_n.py` only. Small targeted changes, do not rewrite the file. With the two new options
left at None (the default) the behaviour must be exactly as today.

## Changes
1. `__init__`: two new keyword parameters after `avoid_noop=False`: `case_prior=None, packet_memory=None`. Store
   `self.case_prior = case_prior or {}` and `self.packet_memory = packet_memory`.
   `case_prior` is a dict `{arm_name: [wins, plays]}` (floats, pseudo-counts from similar cases);
   `packet_memory` is a list of lists of action NAMES (ready packets from similar cases).
2. `choose()` and `p_best()`: where the Beta of an arm is drawn with `a + self.wins[arm]` and
   `b + self.plays[arm] - self.wins[arm]`, add the pseudo-counts: with `cw, cp = self.case_prior.get(arm, (0.0,
   0.0))`, use `a + self.wins[arm] + cw` and `b + self.plays[arm] - self.wins[arm] + (cp - cw)`. Do NOT change
   `self.wins` or `self.plays` (the election rule `self.plays[arm] >= self.elect_min` keeps counting real plays only).
3. `new_partner()`: at the end, if `self.packet_memory`: `index = {name: i for i, name in
   enumerate(self.arms["order"].ids)}`; `packs = {tuple(index[n] for n in p) for p in self.packet_memory if len(p) >= 2
   and all(n in index for n in p)}`; for each arm name in `("order", "nodes")` that is in `self.arms`:
   `self.arms[name].packets |= packs`.

## Test
Add at the end of `test_selector_policy_n.py` (do not change its existing tests; use its helper `make_n`), called
from its main block like the other tests:
1. `p = make_n(arms=("order", "bandit"), case_prior={"bandit": [60.0, 60.0], "order": [0.0, 60.0]})`: call
   `p.choose()` 20 times; at least 18 must return "bandit". Check `p.wins == {"order": 0, "bandit": 0}`.
2. `p = make_n(arms=("order", "bandit"), packet_memory=[["a", "c"], ["b", "z"], ["d"]])`: after `make_n` (it calls
   `new_partner`) `p.arms["order"].packets` must be `{(0, 2)}` ("z" is unknown, ["d"] is too short).
3. `make_n()` with no new option gives the same 15 choices as before the change: compare `p.choose()` 15 times for
   `make_n(seed=4)` built twice, one with `case_prior=None, packet_memory=None` passed explicitly.
Run `python test_selector_policy_n.py` and `python test_selector_elect_noop.py`.

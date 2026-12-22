# COMPITO 20 — write `selector_policy.py` and `test_selector_policy.py`

Write two NEW files in this folder. Do not change any other file.

## Purpose

`SelectorPolicy` is a decision policy that holds two inner policies ("arms") and, before every attempt, chooses
which one plays the whole attempt:

- arm `"order"`: a `PacketPolicy` (from `packet_policy.py`), good when the order of the actions matters;
- arm `"bandit"`: a `ConjectureUCBPolicy` (from `policies.py`), fast, good when every action works on its own.

Both arms observe every transition, whichever arm chose the action, so both keep learning.
The choice is Thompson sampling on the success of the attempts, with a prior that comes from an "order score":
how much the order arm believes that some action works only right after another (from `belief_map.link_probs`).

## Files to read (only these)

`packet_policy.py` (class `PacketPolicy`), `tied_refute.py` (class `TiedRefutePolicy`, the parent of
`PacketPolicy`), `policies.py` (class `ConjectureUCBPolicy` and constant `N_FEAT`), `belief_map.py`
(function `link_probs`), `world.py` (function `goal_distance`), `test_packet_policy.py` (example of how a
`PacketPolicy` is built in a test).

## File 1: `selector_policy.py`

```python
"""SelectorPolicy: before every attempt, Thompson sampling chooses which arm plays (packets or conjecture-ucb);
both arms observe every transition."""
import time
import numpy as np
from belief_map import link_probs
from packet_policy import PacketPolicy
from policies import ConjectureUCBPolicy, N_FEAT
from world import goal_distance


class SelectorPolicy:
    def __init__(self, name, variables, ids, texts, rules, answers=None, seed=0, mode="select",
                 prior_weight=4.0, bias=0.05, **packet_kwargs):
        ...
```

### Constructor

- `self.order = PacketPolicy(name, variables, ids, texts, rules, answers=answers, seed=seed, **packet_kwargs)`
  (all extra keyword arguments, for example `width=20` or `z_link=2.5` or `pair_prior=...`, go to `PacketPolicy`).
- `self.bandit = None` (built when `mean_effect` is set, see below).
- Store `name, variables, mode, prior_weight, bias`; `self.K = len(ids)`.
- `mode` is one of `"select"`, `"order"`, `"bandit"`; any other value raises `ValueError`.
- `self.rng = np.random.default_rng(seed + 1)` (its own generator: never touch the generator of `self.order`).
- `self.plays = {"order": 0, "bandit": 0}`, `self.wins = {"order": 0, "bandit": 0}`.
- `self.current = None`, `self.last_state = None`, `self.goal = None`.
- `self.choice_log = []` (one dict per attempt), `self.observe_ms = []` (one float per observed transition).

IMPORTANT: write the constructor so that the properties below work while `__init__` runs: set
`self.order` FIRST (use `self.__dict__["order"] = ...` is not needed if you assign it before anything else).

### Properties that forward to the order arm

The runners set these attributes on the policy from outside; they must reach `self.order`:

- `mean_effect`: getter returns `self.order.mean_effect`. Setter: `self.order.mean_effect = value`; then build
  the bandit arm from the same effects:
  ```python
  eff = np.asarray(value, dtype=float)                 # shape (K, number of variables)
  M0 = np.zeros((self.K * N_FEAT, len(self.variables)))
  for k in range(self.K):
      M0[k * N_FEAT] = eff[k]
  self.bandit = ConjectureUCBPolicy(self.K, self.variables, lambda st, M0=M0: (M0, 0.0))
  self.bandit.new_partner()
  ```
- `sd`: getter only, returns `self.order.sd` (the same array object, so `policy.sd[6] = 1.0` changes the order arm).
- `tau`, `chance`, `width`: getter returns the attribute of `self.order` (use `getattr(self.order, "tau", 1.0)` for
  `tau` and `getattr(self.order, "chance", 0.0)` for `chance`); setter sets it on `self.order`.

Also define `__getattr__(self, attr)` that forwards any OTHER missing attribute to the order arm (so that
`policy.belief`, `policy.packets`, `policy.explore_log`, `policy.ids` work). Guard against recursion:

```python
def __getattr__(self, attr):
    order = self.__dict__.get("order")
    if order is None:
        raise AttributeError(attr)
    return getattr(order, attr)
```

### Methods

- `new_partner()`: `self.order.new_partner()`; if `self.bandit` is `None` raise
  `RuntimeError("set mean_effect before new_partner")`; else `self.bandit.new_partner()`. Reset `plays`, `wins`,
  `current = None`, `last_state = None`.
- `order_score()`: if `self.order.belief is None` return 0.5. Else `P = link_probs(self.order)` (a K x K array);
  for every action `b`, `m_b = min(1.0, P[:, b].sum())`; return `float(np.mean(m))` (a number in [0, 1]).
- `settle()`: if `self.current` is not `None` and `self.last_state` is not `None`: `ok = goal_distance(self.last_state,
  self.goal, self.variables) == 0`; `self.plays[self.current] += 1`; `self.wins[self.current] += int(ok)`;
  `self.choice_log[-1]["success"] = int(ok)`. Then set `self.current = None`.
- `choose()`: returns `"order"` or `"bandit"`:
  - mode `"order"` -> `"order"`; mode `"bandit"` -> `"bandit"` (no random draw in these two modes);
  - mode `"select"`: `q = self.order_score()`, `w = self.prior_weight`,
    `to = self.rng.beta(1 + w * q + self.wins["order"], 1 + w * (1 - q) + self.plays["order"] - self.wins["order"])`,
    `tb = self.rng.beta(1 + w * (1 - q) + self.wins["bandit"], 1 + w * q + self.plays["bandit"] - self.wins["bandit"])`;
    return `"bandit"` if `tb > to + self.bias` else `"order"`.
  - Store the last `q` in `self.last_q` (in modes `"order"` and `"bandit"` store `None`).
- `start_episode(s, goal)`: `self.settle()`; `self.order.start_episode(s, goal)`; `self.bandit.start_episode(s, goal)`;
  `self.current = self.choose()`; `self.choice_log.append({"arm": self.current, "q": self.last_q, "success": None})`;
  `self.last_state = np.asarray(s, dtype=float).copy()`; `self.goal = goal`.
- `act(s, goal)`: return `int(self.order.act(s, goal))` if `self.current == "order"` else
  `int(self.bandit.act(s, goal))`.
- `observe(s, k, s_next, goal)`: `t0 = time.perf_counter()`; `self.order.observe(s, k, s_next, goal)`;
  `self.bandit.observe(s, k, s_next, goal)`; append `1000 * (time.perf_counter() - t0)` to `self.observe_ms`;
  `self.last_state = np.asarray(s_next, dtype=float).copy()`.

## File 2: `test_selector_policy.py`

A plain script (no pytest needed), run with `python test_selector_policy.py`; it prints `OK` at the end.
Build policies like `test_packet_policy.py` does: variables
`V = ["hunger", "trust", "calm", "attention", "cooperation"]`, the same `rules` dict, `K = 7`,
ids and texts `list("abcdefg")`, `goal = {"conds": [["cooperation", ">=", 8]], "text": "t"}`,
effects `G = np.zeros((K, 5)); G[:, 4] = 0.6; G[2, 4] = 1.0`.

```python
def make(mode, seed=3):
    p = SelectorPolicy("x", V, list("abcdefg"), list("abcdefg"), rules, seed=seed, mode=mode)
    p.tau = 0.0; p.chance = 0.0; p.mean_effect = G; p.sd[6] = 1.0; p.new_partner()
    return p
```

Use a tiny world for attempts: `step(s, k, rng)` returns `np.clip(s + ch, 0, 10)` with
`ch = 0.3 * rng.standard_normal(5)` and `ch[4] += 1.0 if k == 2 else 0.0` (action 2 raises cooperation, the others
do nothing). An attempt: `s = np.full(5, 3.0)`; `p.start_episode(s, goal)`; up to 12 times: `k = p.act(s, goal)`,
`s2 = step(s, k, rng)`, `p.observe(s, k, s2, goal)`, `s = s2`, stop when `s[4] >= 8`.

Checks (each with `assert`):

1. Forwarding: after `make("select")`, `p.order.sd[6] == 1.0`, `p.order.tau == 0.0`, `p.bandit is not None`,
   `np.allclose(p.order.mean_effect, G)`, and `p.belief is p.order.belief`.
2. Bad mode: `SelectorPolicy(..., mode="xyz")` raises `ValueError`.
3. `order_score()` of a fresh policy is a float in `[0, 1]`.
4. Mode `"order"` gives exactly the same actions as a plain `PacketPolicy` built the same way
   (`PacketPolicy("x", V, ids, texts, rules, seed=3)`, then `tau = 0`, `mean_effect = G`, `sd[6] = 1.0`,
   `new_partner()`): play 5 attempts with each, using two random generators created with the same seed
   (`np.random.default_rng(7)`), and compare the lists of actions attempt by attempt.
5. Mode `"bandit"`: after 3 attempts every entry of `choice_log` has `"arm" == "bandit"`.
6. Mode `"select"`: play 30 attempts; `len(choice_log) == 30`; every `"arm"` is `"order"` or `"bandit"`;
   `plays["order"] + plays["bandit"] == 29` (the last attempt is not settled yet); every entry except the last has
   `"success"` in `{0, 1}`; `len(observe_ms) > 0`.
7. Thompson prior: with `prior_weight=1000.0`, `bias=0.0`, and `order_score` replaced by a function returning
   `1.0` (`p.order_score = lambda: 1.0`), 50 calls of `p.choose()` give `"order"` at least 45 times; with a function
   returning `0.0`, they give `"bandit"` at least 45 times.

Print `OK` at the end. Run the test and fix `selector_policy.py` until it prints `OK`.

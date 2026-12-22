# COMPITO 22 — selector with any number of arms, and an option to switch off a losing arm

Write a NEW file `selector_policy_n.py` (do not change `selector_policy.py`, it is the reference).
Read `selector_policy.py` first: the new class keeps all of its behaviour and extends it.

## What the class does

Before every attempt it chooses, by Thompson sampling, which arm plays the whole attempt. Every arm that is not
switched off learns from every transition. Arms:

| name     | class                                   | constructor                                                              |
|----------|-----------------------------------------|--------------------------------------------------------------------------|
| "order"  | `PacketPolicy` (`packet_policy.py`)     | `PacketPolicy(name, variables, ids, texts, rules, answers=answers, seed=seed, **packet_kwargs)` |
| "refute" | `TiedRefutePolicy` (`tied_refute.py`)   | `TiedRefutePolicy(name, variables, ids, texts, rules, answers=answers, seed=seed, **base)` where `base` keeps only the keys of `packet_kwargs` in `("eps", "sd_drift", "sd_effect", "depth", "width")` |
| "nodes"  | `NodeLearnPolicy` (`node_learn_policy.py`) | `NodeLearnPolicy(name, variables, ids, texts, rules, answers=answers, seed=seed, **packet_kwargs, **node_kwargs)` |
| "bandit" | `ConjectureUCBPolicy` (`policies.py`)   | built in the `mean_effect` setter exactly as in `selector_policy.py` |

Import `TiedRefutePolicy` and `NodeLearnPolicy` inside `__init__`, only when the arm is requested.

## Signature

```python
class SelectorPolicy:
    def __init__(self, name, variables, ids, texts, rules, answers=None, seed=0, mode="select",
                 arms=("order", "bandit"), prior_weight=4.0, bias=0.05,
                 freeze=False, freeze_p=0.05, freeze_min=3, freeze_draws=400, node_kwargs=None, **packet_kwargs):
```

- `arms` must contain "order" (it gives the order score and receives the forwarded attributes); raise ValueError
  otherwise, or for an unknown name.
- `mode`: "select" (choose among `arms`), or one arm name ("order", "refute", "nodes", "bandit") = always that arm
  (it must be in `arms`, else ValueError).
- Keep: `self.arms` = dict name -> policy in the order of `arms` (the bandit is added by the `mean_effect` setter),
  `self.arm_names = list(arms)`, `self.active = list(arms)` (arms not switched off), `self.plays`, `self.wins`
  (dicts with every arm name, value 0), `self.current`, `self.last_state`, `self.goal`, `self.last_q`,
  `self.choice_log = []`, `self.observe_ms = []`, `self.freeze_log = []`.
- `self.rng = np.random.default_rng(seed + 1)` (choice), `self.frng = np.random.default_rng(seed + 2)` (freeze only).
  The two must stay separate: with `freeze=False` the choices must be identical to `selector_policy.py`.

## Properties (structure arms = every arm except "bandit")

- `mean_effect`: getter from "order"; setter sets it on every structure arm, then builds the bandit as in
  `selector_policy.py` and calls its `new_partner()`; stores it in `self.arms["bandit"]` if "bandit" is in `arms`.
- `sd`: getter returns `self.arms["order"].sd`. Add `set_sd(index, value)`: `p.sd[index] = value` on every
  structure arm.
- `tau`, `chance`, `width`: getter from "order" (as now); setter sets the value on every structure arm.
- `__getattr__` forwards anything else to "order", as now.

## Methods

- `new_partner()`: `new_partner()` on every arm; RuntimeError if "bandit" is in `arms` and `mean_effect` was never
  set; reset `plays`, `wins`, `active = list(self.arm_names)`, `current`, `last_state`.
- `order_score()`: as in `selector_policy.py`, using `self.arms["order"]`.
- `prior(arm, q)`: returns `(a, b)`: structure arms `(1 + w*q, 1 + w*(1-q))`, bandit `(1 + w*(1-q), 1 + w*q)`,
  with `w = self.prior_weight`.
- `choose()`: locked mode -> that arm (`last_q = None`). Else `q = order_score()`, `last_q = q`; for each arm of
  `self.active`, IN THAT ORDER, draw `t = rng.beta(a + wins, b + plays - wins)`; add `bias` to the draw of "order";
  return the arm with the largest value; on a tie the first one in `self.active`.
  With `arms=("order", "bandit")` this gives exactly the choices of `selector_policy.py`.
- `settle()`: as now (records `plays`, `wins`, `success` in the last `choice_log` entry); then, if `freeze` is True,
  call `maybe_freeze()`.
- `maybe_freeze()`: only in "select" mode and with 2 or more active arms. Draw `freeze_draws` samples of every
  active arm's Beta (same prior + counts as `choose`, same `bias` for "order") with `self.frng`; `p_best[arm]` =
  fraction of draws where the arm is the largest. Every arm with `p_best < freeze_p` and
  `plays >= freeze_min` is switched off: removed from `self.active`, appended to `freeze_log` as
  `{"attempt": len(self.choice_log), "arm": arm, "p_best": value}`. Never switch off the last active arm.
- `start_episode(s, goal)`: `settle()`; `start_episode(s, goal)` on every ACTIVE arm; choose; append
  `{"arm": ..., "q": ..., "success": None}` to `choice_log`; store `last_state` (copy, float) and `goal`.
- `act(s, goal)`: `int(self.arms[self.current].act(s, goal))`.
- `observe(s, k, s_next, goal)`: `observe` on every ACTIVE arm, timed together in ms into `observe_ms` as now; store
  `last_state`.

## Test: write `test_selector_policy_n.py`

Copy the set-up of `test_selector_policy.py` (same small world and helpers) and check:

1. `arms=("order","bandit")`, `mode="select"`: over the same attempts, the arm choices and actions equal those of
   `selector_policy.SelectorPolicy` with the same arguments.
2. `mode="order"` gives the same actions as a plain `PacketPolicy`; `mode="refute"` (with
   `arms=("order","refute","bandit")`) the same actions as a plain `TiedRefutePolicy` built with the same `base`
   arguments and the same `mean_effect`.
3. `arms=("order","refute","bandit")`, `freeze=True`, `freeze_p=0.5`, `freeze_min=1`: after some attempts
   `freeze_log` is not empty, a switched-off arm is never chosen again, and its `observe` is no longer called
   (wrap it with a counter).
4. Unknown arm name, missing "order", locked mode not in `arms` -> ValueError.

Print `OK` at the end. Run it with `python test_selector_policy_n.py`.
Small, careful code; do not change any other file.

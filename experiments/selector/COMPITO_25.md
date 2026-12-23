# COMPITO 25 — two options for the selector: elect the winner, never repeat an action that changed nothing

File to change: `selector_policy_n.py` (class `SelectorPolicy`). New file: `test_selector_elect_noop.py`.
Make small targeted changes in `selector_policy_n.py`: do not rewrite the file, do not change any existing behaviour
when the new options are off. Do not touch any other file.

## Purpose

1. **elect**: when one arm is very probably the best, it becomes the only active arm (the others stop playing and
   learning). This uses the same draws as the existing `maybe_freeze`.
2. **avoid_noop**: within an attempt, if the chosen arm proposes an action that left the state exactly unchanged
   since the last change of state, the selector plays a random other action instead (whatever the arm).

## Changes in `selector_policy_n.py`

1. `__init__`: add four keyword parameters after `freeze_draws=400`:
   `elect=False, elect_p=0.95, elect_min=10, avoid_noop=False`. Store them as attributes with the same names. Also set
   `self.elect_log = []`, `self.noop = set()`, `self.noop_avoided = 0`,
   `self.noop_rng = np.random.default_rng(seed + 4)`.

2. New method `p_best(self)`: returns a dict `{arm: probability that the arm is the best}` over `self.active`,
   computed exactly as in `maybe_freeze` today: for every active arm draw `self.frng.beta(...)` of size
   `self.freeze_draws` with `self.arm_prior(arm, self.order_score())` plus wins and losses, add `self.bias` for
   `"order"`, stack, `argmax` over arms, mean of `best == i`.
   Then change `maybe_freeze` to use `pb = self.p_best()` and keep its loop and its rule unchanged
   (`p_best < freeze_p and plays >= freeze_min and len(active) > 1`). The draws must be the same as before, in the
   same order, so that `freeze=True` gives the same results as before.

3. New method `maybe_elect(self)`:
   - return if `self.mode != "select"` or `len(self.active) < 2`;
   - `pb = self.p_best()`;
   - for each arm in `self.active` (in order): if `pb[arm] >= self.elect_p` and `self.plays[arm] >= self.elect_min`:
     set `self.active = [arm]`, append `{"attempt": len(self.choice_log), "arm": arm, "p_best": pb[arm]}` to
     `self.elect_log`, and return.

4. `settle`: after the existing `if self.freeze: self.maybe_freeze()`, add `if self.elect: self.maybe_elect()`.

5. `new_partner`: also reset `self.elect_log = []` is NOT wanted (keep the log over the whole series); only add
   `self.noop = set()`.

6. `start_episode`: at the start (after `self.settle()`), add `self.noop = set()`.

7. `act`: today it returns `int(self.arms[self.current].act(s, goal))`. New version:
   ```
   arm = self.arms[self.current]
   a = int(arm.act(s, goal))
   if self.avoid_noop and a in self.noop:
       others = [j for j in range(self.K) if j not in self.noop]
       if others:
           a = int(self.noop_rng.choice(others))
           self.noop_avoided += 1
           for attr in ("queue", "nqueue"):
               if hasattr(arm, attr):
                   setattr(arm, attr, [])
   return a
   ```

8. `observe`: after the existing code (after `self.last_state = ...`), add:
   ```
   if self.avoid_noop:
       if np.allclose(np.asarray(s, dtype=float), np.asarray(s_next, dtype=float), atol=1e-9):
           self.noop.add(int(k))
       else:
           self.noop = set()
   ```

## Test `test_selector_elect_noop.py` (plain script with asserts, prints `ALL OK` at the end)

Copy the helpers `V`, `rules`, `K`, `goal`, `G`, `make_n`, `step`, `attempt` from `test_selector_policy_n.py`
(the same code; do not import that file, it runs its own tests on import).

1. Options off = before: `p1 = make_n(arms=("order", "refute", "bandit"))` and
   `p2 = make_n(arms=("order", "refute", "bandit"), elect=False, avoid_noop=False, freeze=False)`; run 15 attempts
   on each with `np.random.default_rng(21)` (one rng per policy, same seed); the lists of actions must be equal.
2. Freeze unchanged: `p1 = make_n(arms=("order", "refute", "bandit"), freeze=True)`, run 15 attempts, keep
   `p1.freeze_log` and the actions; `p2` the same with `elect=False, avoid_noop=False` added: same actions, same
   `freeze_log`.
3. Elect: `p = make_n(arms=("order", "refute", "bandit"), elect=True)`; set
   `p.plays = {"order": 20, "refute": 20, "bandit": 20}`, `p.wins = {"order": 20, "refute": 0, "bandit": 0}`;
   call `p.maybe_elect()`; assert `p.active == ["order"]` and `len(p.elect_log) == 1`.
   Second case: new `p`, `p.plays = {"order": 5, "refute": 20, "bandit": 20}`,
   `p.wins = {"order": 5, "refute": 0, "bandit": 0}`; `p.maybe_elect()`; assert `len(p.active) == 3` (fewer than
   `elect_min` plays).
4. Avoid noop, with a stub arm:
   ```
   class Stub:
       def __init__(self): self.queue = [1, 2]
       def act(self, s, goal): return 2
       def observe(self, s, k, s_next, goal): pass
       def start_episode(self, s, goal): pass
       def new_partner(self): pass
   p = make_n(arms=("order", "bandit"), mode="order", avoid_noop=True)
   stub = Stub(); p.arms["order"] = stub; p.current = "order"
   s = np.full(5, 3.0)
   p.observe(s, 2, s.copy(), goal)          # action 2 changed nothing
   assert p.noop == {2}
   a = p.act(s, goal); assert a != 2 and p.noop_avoided == 1 and stub.queue == []
   p.observe(s, a, s + 1.0, goal)           # the state changed
   assert p.noop == set() and p.act(s, goal) == 2
   ```
   (`make_n` calls `new_partner`, which is fine before the stub is set.)
5. Run the existing `test_selector_policy_n.py` too: it must still pass.

Run with `python test_selector_elect_noop.py` and `python test_selector_policy_n.py` (environment variable
`OMP_NUM_THREADS=1`).

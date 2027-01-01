# COMPITO 30 — shared exploration in the selector (selector_policy_n.py)

File to change: `selector_policy_n.py` only. Make small targeted changes: do not rewrite the file. With the new option
off (`share_explore=False`, the default) the behaviour must be exactly as today.

## Why

The selector holds several arms (`self.arms`: "order" = packets, "refute", "nodes", "bandit"). At every attempt it
chooses one arm by Thompson sampling (`choose()`), only that arm acts, and all active arms observe every step.
The packet arms ("order", and "nodes" which is also a PacketPolicy) sometimes enter *exploration*: their attribute
`exploring` becomes True in their `start_episode`, and then their `act` plays pairs of actions on purpose to find
links. Today this exploration only happens if Thompson sampling picks that arm for the attempt; otherwise the arm
counts the attempt as spent exploration without exploring. With shared exploration, an attempt where an active arm
wants to explore is given to that arm, whatever Thompson sampling would choose, and it does not count for or against
any arm in the selector's scores.

## Changes

1. `__init__`: new keyword parameter `share_explore=False` (put it after `avoid_noop=False`); store it as
   `self.share_explore`. Also `self.explore_turn = False` and `self.n_explore_turns = 0`.
2. `start_episode`: after `self.current = self.choose()` add:
   ```
   self.explore_turn = False
   if self.share_explore and self.mode == "select":
       for arm in ("order", "nodes"):
           if arm in self.active and getattr(self.arms[arm], "exploring", False):
               self.current = arm
               self.explore_turn = True
               self.n_explore_turns += 1
               break
   ```
   and in the dict appended to `self.choice_log` in the next line add the key `"explore": self.explore_turn`
   (keep the other keys as they are).
3. `settle`: when `self.explore_turn` is True, do not change `self.plays` and `self.wins` (still write
   `self.choice_log[-1]["success"]`). Everything else in `settle` stays as it is (set `self.current = None`, freeze,
   elect).

## Test

Create `test_selector_share_explore.py`. Build a selector the same way `test_selector_elect_noop.py` does (read it and
copy its set-up), with `share_explore=True` and arms ("order", "refute").
- Set by hand `sel.arms["order"].exploring = True` is not enough because `start_episode` of the arm recomputes it;
  instead patch the arm: after `sel.start_episode(...)`-like calls, check the logic with a small fake: replace
  `sel.arms["order"].start_episode` by a function that sets `sel.arms["order"].exploring = True`, call
  `sel.start_episode(s, goal)`, and check `sel.current == "order"`, `sel.explore_turn is True`,
  `sel.choice_log[-1]["explore"] is True`, `sel.n_explore_turns == 1`.
- Then call `sel.settle()` and check that `sel.plays` and `sel.wins` are unchanged.
- With `share_explore=False` and the same fake, `sel.choice_log[-1]["explore"]` is False and `settle()` adds 1 to
  `sel.plays[sel.current]` as today.

Run `python test_selector_share_explore.py` and `python test_selector_elect_noop.py`.

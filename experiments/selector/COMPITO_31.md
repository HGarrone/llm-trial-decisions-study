# COMPITO 31 — shared exploration inside the attempt (selector_policy_n.py)

File to change: `selector_policy_n.py` only. Make small targeted changes: do not rewrite the file. With the new option
off (`share_pairs=False`, the default) the behaviour must be exactly as today.

## Why

The selector holds several arms (`self.arms`: "order" = packets, "refute", "nodes", "bandit"); at every attempt it
chooses one arm (`self.current`, by `choose()`), only that arm acts, and all active arms observe every step. The
packet arms ("order", and "nodes" which is also a PacketPolicy) sometimes want to *explore*: their attribute
`exploring` is True after their `start_episode`, and then they try one pair of actions on purpose (a preparation
token `p`, a tuple of actions, then an action `b`). Today the pair is tried only when that arm is the chosen one.
New: when another arm is chosen, the exploring arm plays only its pair at the start of the attempt, then the chosen
arm plays the rest of the attempt as usual. The attempt counts for the chosen arm as today.

## Existing method to use

`PacketPolicy.pick(s, goal)` returns the best pair to try as `(p, b)` (p a tuple of action indices, b an action
index) or None. PacketPolicy.act turns it into a sequence like this: `[b] if p == () else list(p) + [b]`.

## Changes

1. `__init__`: new keyword parameter `share_pairs=False` after `avoid_noop=False`; store `self.share_pairs`. Also
   `self.prefix = []` and `self.n_shared_pairs = 0`.
2. `start_episode`: after `self.current = self.choose()` and before the `self.choice_log.append(...)` line, add:
   ```
   self.prefix = []
   if self.share_pairs and self.mode == "select" and not getattr(self.arms[self.current], "exploring", False):
       for arm in ("order", "nodes"):
           if arm in self.active and arm != self.current and getattr(self.arms[arm], "exploring", False):
               best = self.arms[arm].pick(s, goal)
               if best is not None:
                   p, b = best
                   self.prefix = [int(b)] if tuple(p) == () else [int(a) for a in p] + [int(b)]
                   self.n_shared_pairs += 1
               break
   ```
   In the dict appended to `self.choice_log` add the key `"pair": list(self.prefix)` (keep the other keys).
3. `act`: at the very beginning, before the arm is asked:
   ```
   if self.prefix:
       return int(self.prefix.pop(0))
   ```
   (the rest of `act` stays as it is).

## Test

Create `test_selector_share_pairs.py`. Build a selector the same way `test_selector_elect_noop.py` does (read it and
copy its set-up) with `share_pairs=True`, arms ("order", "refute"), mode "select".
- Replace `sel.choose` by a function returning "refute", replace `sel.arms["order"].start_episode` by a function that
  sets `sel.arms["order"].exploring = True`, and `sel.arms["order"].pick` by a function returning `((1,), 3)`.
  Call `sel.start_episode(s, goal)`: check `sel.prefix == [1, 3]`, `sel.n_shared_pairs == 1`,
  `sel.choice_log[-1]["pair"] == [1, 3]`, `sel.current == "refute"`. Then `sel.act(s, goal)` returns 1, the next
  call returns 3, and the next call returns whatever the refute arm returns (check `sel.prefix == []`).
- Same set-up but `choose` returns "order" (the exploring arm itself): `sel.prefix == []`.
- With `share_pairs=False`: `sel.prefix == []` and `sel.choice_log[-1]["pair"] == []`.

Run `python test_selector_share_pairs.py` and `python test_selector_elect_noop.py`.

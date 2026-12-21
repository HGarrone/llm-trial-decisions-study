"""
The condition world: like the chain world, but actions are linked by conditions instead of fixed chains. Any of the
`from` actions of a condition, done in order, produces it; it holds for the next `lasts` actions. An action whose
`requires` are not all held harms with the penalty given by `wrong` (a2_wrong or a3_wrong).
"""
import numpy as np

from antibandit import RULES, ChainPartner, holds
from world import goal_distance


def new_memory():
    """Memory at the start: (previous shown action or -1, last shown actions most recent first, True if the previous
    action was done in order, timers ((condition name, remaining), ...) sorted by name with remaining > 0)."""
    return (-1, (), False, ())


class ConditionPartner(ChainPartner):
    """A partner whose actions work when their required conditions hold, instead of in a fixed chain."""

    def __init__(self, partner, perm, effects, rules):
        super().__init__(partner, perm, effects, rules)
        self.conds = {name: ({partner.ids.index(a) for a in info["from"]}, info["lasts"])
                      for name, info in effects["conditions"].items()}
        self.requires = {partner.ids.index(a): list(cs) for a, cs in effects["requires"].items()}
        self.wrong = {partner.ids.index(a): effects["rules"][effects["wrong"][a]]
                      for a in effects["wrong"]}
        self.reset()

    def reset(self):
        """Reset the memory."""
        self.memory = new_memory()

    def transition(self, s, j, memory, z=None):
        """(next state, next memory) after shown action j from s with the given memory: conditions, then context, then
        recency, then costly mistakes, then drift and noise (none when z is None). Does not change self.memory."""
        s = np.asarray(s, dtype=np.float64)
        k = self.perm[j]
        prev = memory[0]
        full = self.partner.A[k] + self.partner.B[k] @ (s - 5.0)
        base = full.copy()
        in_order = False

        if "chains" in self.rules:
            held = {name for name, left in memory[3]}
            in_order = all(c in held for c in self.requires.get(k, []))
            if not in_order:
                base = self.wrong[k] * np.abs(full)
        else:
            in_order = True

        if "context" in self.rules:
            if k in self.needs and not holds(s, self.needs[k]):
                base = self.context_wrong * np.abs(full)
            elif k in self.fades and holds(s, self.fades[k]):
                base = base * self.fade_factor
        if "recency" in self.rules and j in memory[1]:
            g0 = memory[1].index(j)
            base = base * self.recency[g0]
            if g0 == 0:                                          # repeated at once: the partner gets annoyed
                base[self.partner.vi["trust"]] -= self.repeat_annoy
                base[self.partner.vi["calm"]] -= self.repeat_annoy

        if "costly" in self.rules:
            base = np.where(base < 0, base * self.loss_factor, base)

        change = base + self.partner.drift(s)
        if z is not None:
            change = change + self.partner.noise_sd * np.asarray(z)
        s_next = np.clip(s + change, 0.0, 10.0)
        timers = {name: left - 1 for name, left in memory[3] if left - 1 > 0}
        if in_order:
            for name, (sources, lasts) in self.conds.items():
                if k in sources:
                    timers[name] = lasts
        memory_next = (j, ((j,) + memory[1])[:len(self.recency)], in_order,
                       tuple(sorted(timers.items())))
        return s_next, memory_next

    def expected(self, s, j):
        """Compute expected next state without updating memory."""
        return self.transition(s, j, self.memory)[0]

    def step(self, s, j, z):
        """Update memory and return next state."""
        s_next, memory_next = self.transition(s, j, self.memory, z)
        self.memory = memory_next
        return s_next

"""
The chain world (anti-bandit, version 2): four chains of three actions (A1 prepares, A2 works only right after A1,
A3 only right after a correct A2; out of order A2 harms and A3 harms a lot), recency (an action done again soon
has less effect: rules.recency[g - 1] of it when it was done g = 1..4 steps before; repeated at once it has
none and the partner gets annoyed, losing repeat_annoy of trust and of calm),
context (an action with `needs` harms when its condition on the state is false; one with `fades` keeps fade_factor of
its effect when its condition is true) and costly mistakes (negative effects count double; after max_errors actions
that move the partner away from the goal the episode ends). Each rule can be switched on alone.
"""
import numpy as np

from world import goal_distance

RULES = ("chains", "recency", "context", "costly")


def new_memory():
    """Memory at the start of an episode: (previous shown action or -1, the last shown actions most recent first,
    True if the previous action was a correctly done chain step A1 or A2, i.e. it prepared the next step)."""
    return (-1, (), False)


def holds(s, cond):
    """True when the condition (variable index, op, threshold) holds in state s."""
    vi, op, th = cond
    if op == ">=":
        return bool(s[vi] >= th)
    if op == "<=":
        return bool(s[vi] <= th)
    raise ValueError(f"unknown operator {op!r}")


class ChainPartner:
    """A partner whose response depends on the previous action in a chain."""
    
    def __init__(self, partner, perm, effects, rules):
        if not all(r in RULES for r in rules):
            raise ValueError(f"unknown rule in {rules!r}")
        self.partner = partner
        self.perm = list(perm)
        self.rules = frozenset(rules)
        self.rho = partner.rho
        self.texts = [partner.texts[k] for k in self.perm]
        self.ids = [partner.ids[k] for k in self.perm]
        self.memory = new_memory()
        
        # Extract rules from effects
        self.recency = list(effects["rules"]["recency"])
        self.context_wrong = effects["rules"]["context_wrong"]
        self.repeat_annoy = effects["rules"].get("repeat_annoy", 0.0)
        self.fade_factor = effects["rules"]["fade_factor"]
        self.a2_wrong = effects["rules"]["a2_wrong"]
        self.a3_wrong = effects["rules"]["a3_wrong"]
        self.loss_factor = effects["rules"]["loss_factor"]
        self.max_errors = effects["rules"]["max_errors"] if "costly" in rules else None
        self.error_margin = effects["rules"].get("error_margin", 0.0)
        
        # Build position mapping
        self.position = {}
        for c, chain in enumerate(effects["chains"]):
            for p, action_id in enumerate(chain, 1):
                true_idx = partner.ids.index(action_id)
                self.position[true_idx] = (c, p)
        self.needs, self.fades, self.alone = {}, {}, {}
        for action in effects["actions"]:
            true_idx = partner.ids.index(action["id"])
            for key, table in (("needs", self.needs), ("fades", self.fades)):
                if key in action:
                    name, op, th = action[key]
                    table[true_idx] = (partner.vi[name], op, th)
            if "alone" in action:                                  # what a second step does without its preparation
                self.alone[true_idx] = np.asarray(action["alone"], dtype=np.float64)

    def reset(self):
        """Reset the memory."""
        self.memory = new_memory()

    def transition(self, s, j, memory, z=None):
        """(next state, next memory) after shown action j from s with the given memory: chains, then context, then
        recency, then costly mistakes, then drift and noise (none when z is None). Does not change self.memory."""
        s = np.asarray(s, dtype=np.float64)
        k = self.perm[j]
        prev = memory[0]
        prev_true = self.perm[prev] if prev >= 0 else None
        full = self.partner.A[k] + self.partner.B[k] @ (s - 5.0)
        base = full.copy()
        prepared = False
        
        if "chains" in self.rules and k in self.position:
            chain_idx, pos = self.position[k]
            if pos == 1:
                prepared = True
            elif pos == 2:
                if self.position.get(prev_true) == (chain_idx, 1) and memory[2]:
                    prepared = True
                else:
                    base = self.alone[k].copy() if k in self.alone else self.a2_wrong * np.abs(full)
            elif pos == 3:
                if not (self.position.get(prev_true) == (chain_idx, 2) and memory[2]):
                    base = self.a3_wrong * np.abs(full)
        else:
            prepared = False
            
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
        memory_next = (j, ((j,) + memory[1])[:len(self.recency)], prepared)
        
        return s_next, memory_next

    def expected(self, s, j):
        """Compute expected next state without updating memory."""
        return self.transition(s, j, self.memory)[0]

    def step(self, s, j, z):
        """Update memory and return next state."""
        s_next, memory_next = self.transition(s, j, self.memory, z)
        self.memory = memory_next
        return s_next


def plan_action(partner, s, memory, goal, variables, depth=6, width=20):
    """First action of the best sequence found by beam search over the noise-free transition (lowest distance to the
    goal, then the shallowest; stops at the first sequence that reaches the goal)."""
    n = len(partner.texts)
    beam = [(np.asarray(s, dtype=np.float64), memory, None)]
    best = (float("inf"), depth + 1, 0)
    for level in range(1, depth + 1):
        children = []
        for state, mem, first in beam:
            for j in range(n):
                s2, m2 = partner.transition(state, j, mem)
                d = goal_distance(s2, goal, variables)
                f = j if first is None else first
                if d == 0:
                    return int(f)
                children.append((d, f, s2, m2))
                if d < best[0] - 1e-9:
                    best = (d, level, f)
        children.sort(key=lambda c: (c[0], c[1]))
        beam = [(s2, m2, f) for d, f, s2, m2 in children[:width]]
    return int(best[2])

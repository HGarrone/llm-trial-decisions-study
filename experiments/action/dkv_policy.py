import numpy as np

import policies
from tied_refute import TiedRefutePolicy
from world import goal_distance, state_text


class DecideKVPlanPolicy(TiedRefutePolicy):
    """docstring"""
    def __init__(self, *args, idx=None, mode="always", n_plans=5, margin=0.1, **kwargs):
        super().__init__(*args, **kwargs)
        self.idx = idx
        self.mode = mode
        self.n_plans = n_plans
        self.margin = margin
        self.n_llm = 0
        self.n_calc = 0

    def plans(self, s, goal):
        rules = []
        weights = []
        biases = []
        for j in range(self.K):
            h = self.belief.sample_index(j, self.rng)
            rule = self.rules_of(j, h)
            w, g = self.belief.sample_weights(j, h, self.rng)
            rules.append(rule)
            weights.append(w)
            biases.append(g)

        beam = [(np.asarray(s, float), self.memory, None, ())]
        best = {}
        n = 0                      # evaluation order: the current calculation keeps the first (shortest) plan among equals
        for _ in range(self.depth):
            children = []
            for state, mem, first, seq in beam:
                for j in range(self.K):
                    s2 = np.clip(state + self.change(state, j, mem, rules[j], weights[j], biases[j]), 0, 10)
                    d = goal_distance(s2, goal, self.variables)
                    f = j if first is None else first
                    q = seq + (j,)
                    n += 1
                    if f not in best or d < best[f][0] - 1e-9:
                        best[f] = (d, q, s2, n)
                    if d > 0:
                        children.append((d, f, s2, self.advance(mem, j, rules[j][0], rules[j][1]), q))
            children.sort(key=lambda c: (c[0], c[1]))
            beam = [(s2, m2, f, q) for d, f, s2, m2, q in children[:self.width]]
        order = sorted(best.items(), key=lambda it: (round(it[1][0], 6), it[1][3]))
        return [(d, f, seq, state) for f, (d, seq, state, _) in order]

    def describe(self, s, goal, top):
        text = policies.situation(s, goal, self.variables) + "\nA calculator that learned from your past trials forecasts these plans:"
        for d, first, seq, state in top:
            text += "\n- " + ", then ".join(self.texts[j] for j in seq) + f": partner {state_text(state, self.variables)}" + (" (goal reached)" if d == 0 else f" (still {d:.1f} from the goal)")
        text += "\nUse the forecasts and your common sense: the calculator may be wrong. Choose the first action of the plan you follow."
        return text

    def act(self, s, goal):
        p = self.plans(s, goal)
        top = p[:self.n_plans]
        if self.mode == "ties":                                  # only the plans the calculation cannot tell apart from the best
            top = [t for t in top if t[0] - top[0][0] <= self.margin]
        if self.idx is None or self.mode == "never" or len(top) == 1 or (self.mode == "unsure" and top[1][0] - top[0][0] > self.margin):
            self.n_calc += 1
            return int(top[0][1])
        allowed = {self.texts[t[1]] for t in top}
        ans = self.idx.choose(self.describe(s, goal, top), exclude=[x for x in self.texts if x not in allowed])
        self.n_llm += 1
        return self.texts.index(ans.choice)

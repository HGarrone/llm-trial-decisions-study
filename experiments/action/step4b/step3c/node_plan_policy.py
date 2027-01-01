"""NodePlanPolicy: TiedRefutePolicy planning with categories learned from the node needs."""
import numpy as np
from antibandit import holds
from conditions import ages, in_order
from node_policy import NodePolicy
from packet_policy import PacketPolicy
from tied_refute import TiedRefutePolicy, tied_category
from world import goal_distance


class NodePlanPolicy(NodePolicy):
    """TiedRefutePolicy, but the predicted change of an action uses the learned needs when it has one."""

    def node_change(self, s, j, memory, done, rule, w, g):
        """Predicted change of the state after action j under one rule and one sample of the effects."""
        pred, level, need, fade = rule
        if need is not None and not holds(s, need):
            cat = 3
        elif j in self.need:
            if in_order(j, ages(done), self.need, getattr(self, "dur", None)):
                cat = 0
            else:
                cat = 2 if level == 3 else 1
        else:
            cat = tied_category(s, memory, pred, level, need)
        ff = self.fade_factor if cat != 3 and fade is not None and holds(s, fade) else 1.0
        m = self.recency[memory[1].index(j)] if j in memory[1] else 1.0
        annoy = 1.0 if memory[1][:1] == (j,) else 0.0
        return w[0] + (s - 5) / 5 @ w[1:6] + self.F[cat][g] * ff * m * w[6] + annoy * w[7]

    def act(self, s, goal):
        """First action of the best sequence planned on one sampled structure, through the learned needs."""
        if self.exploring and self.wrong < self.max_wrong:
            return PacketPolicy.act(self, s, goal)
        if getattr(self, "probing", False) and self.nqueue:        # follow a waiting trial to its end
            a = int(self.nqueue.pop(0))
            if not self.nqueue:
                self.probing = False
                self.probe_done += 1
            return a
        if not self.need:
            return TiedRefutePolicy.act(self, s, goal)
        K = self.K
        rules = [None] * K
        ws = [None] * K
        gs = [None] * K
        for j in range(K):
            h = self.belief.sample_index(j, self.rng)
            rules[j] = self.rules_of(j, h)
            ws[j], gs[j] = self.belief.sample_weights(j, h, self.rng)
        beam = [(np.asarray(s, float), self.memory, self.done, None)]
        best = (np.inf, 0)
        for _ in range(self.depth):
            children = []
            for state, mem, done, first in beam:
                for j in range(K):
                    s2 = np.clip(state + self.node_change(state, j, mem, done, rules[j], ws[j], gs[j]), 0, 10)
                    d = goal_distance(s2, goal, self.variables)
                    f = j if first is None else first
                    if d == 0:
                        return int(f)
                    children.append((d, f, s2, self.advance(mem, j, rules[j][0], rules[j][1]),
                                     (((j, in_order(j, ages(done), self.need, getattr(self, "dur", None))),) + done)[:4]))
                    if d < best[0] - 1e-9:
                        best = (d, f)
            children.sort(key=lambda c: (c[0], c[1]))
            beam = [(s2, m2, done2, f) for d, f, s2, m2, done2 in children[:self.width]]
        return int(best[1])
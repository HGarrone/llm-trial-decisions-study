"""Link testing on top of TiedRefutePolicy: after some failed attempts, test whether an action b works only
right after a candidate cause a, then continue with the normal calculation. numpy only."""
import numpy as np

from belief_map import link_probs
from tied_refute import TiedRefutePolicy, tied_pred
from world import goal_distance


class LinkTestPolicy(TiedRefutePolicy):
    """Normal policy, plus a small a-then-b experiment at the start of an attempt when the last attempts failed."""

    def __init__(self, *args, stall=3, max_tests=4, chooser="belief", boost=0.0, table=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.stall = stall
        self.max_tests = max_tests
        self.chooser = chooser
        self.boost = boost                                         # belief given to a link when it is put to the test
        self.table = table or {}                                   # DecideKV's causes of every action (ids), best first
        self.test_rng = np.random.default_rng(kwargs.get("seed", 0) + 99)
        self.fails = 0
        self.queue = []
        self.fresh = False
        self.count = np.zeros((self.K, self.K), dtype=int)  # count[a, b] = times b was done right after a
        self.pending = None
        self.hot = None
        self.test_log = []
        self.n_llm = 0
        self.started = False

    def benefit(self, s, goal):
        """Array (K,): max(0, goal_distance(s) - goal_distance(clip(s + G[b], 0, 10))) per action b."""
        s = np.asarray(s, float)
        G = np.asarray(self.mean_effect)
        d0 = goal_distance(s, goal, self.variables)
        out = np.zeros(self.K, dtype=float)
        for b in range(self.K):
            s2 = np.clip(s + G[b], 0, 10)
            out[b] = max(0.0, d0 - goal_distance(s2, goal, self.variables))
        return out

    def pick_effect(self, s, goal, P):
        """Allowed b: P[:, b].max() <= 0.5, benefit > 0.1, some candidate; best score benefit / (1 + tests)."""
        benefit = self.benefit(s, goal)
        best = None
        best_score = -1.0
        for b in range(self.K):
            if P[:, b].max() > 0.5 or benefit[b] <= 0.1 or not self.candidates(b):
                continue
            tests = sum(1 for e in self.test_log if e["b"] == b)
            score = benefit[b] / (1 + tests)
            if score > best_score:
                best_score = score
                best = b
        return best

    def candidates(self, b):
        """Actions a != b that have never been followed by b, in index order."""
        return [a for a in range(self.K) if a != b and self.count[a, b] == 0]

    def pick_cause(self, s, goal, b, P):
        """One candidate a of b: belief picks the highest P[a, b], random picks uniformly."""
        cands = self.candidates(b)
        if self.chooser == "belief":
            best = None
            best_p = -1.0
            for a in cands:
                if float(P[a, b]) > best_p:
                    best_p = float(P[a, b])
                    best = a
            return best
        if self.chooser == "llm":                                  # DecideKV's best cause not tried yet, else the belief's
            for a in (self.ids.index(x) for x in self.table[self.ids[b]]):
                if a in cands:
                    self.n_llm += 1
                    return a
            return max(cands, key=lambda a: (float(P[a, b]), -a))
        if self.chooser == "random":
            return int(self.test_rng.choice(cands))
        raise ValueError("unknown chooser: %r" % (self.chooser,))

    def raise_belief(self, a, b, p):
        """Move the prior of action b so that the link a -> b is believed with probability boost."""
        links = [x for x in range(1, 2 * self.K - 1) if tied_pred(self.K, b, x)[0] == a]
        add = np.log(self.boost / (1 - self.boost)) - np.log(p / (1 - p))
        mask = np.isin(self.li, links)
        self.belief.logpriors[b][mask] += add
        self.belief.score[b][mask] += add

    def prepare(self, a, P):
        """List of actions ending with a; prepend the probable predecessor of the first while it helps."""
        seq = [a]
        while len(seq) < 2:
            first = seq[0]
            p = int(np.argmax(P[:, first]))
            if float(P[p, first]) > 0.5 and p not in seq:
                seq.insert(0, p)
            else:
                break
        return seq

    def start_episode(self, s, goal):
        """Count the failed attempt, reset the memory, and let the first act consider a test."""
        if self.started:
            self.fails += 1
        self.started = True
        super().start_episode(s, goal)
        self.queue = []
        self.fresh = True
        self.pending = None

    def act(self, s, goal):
        """Plan a test on the first act of an attempt after a stall; follow the queue if there is one."""
        if self.fresh:
            self.fresh = False
            if self.fails >= self.stall:
                self.plan_test(s, goal)
        if self.queue:
            return int(self.queue.pop(0))
        return super().act(s, goal)

    def plan_test(self, s, goal):
        """Queue a-then-b: the hot pair if there is one, else the best effect and a chosen cause."""
        s = np.asarray(s, float)
        P = link_probs(self)
        if self.hot is not None:
            a, b = self.hot
        else:
            b = self.pick_effect(s, goal, P)
            if b is None:
                return
            a = self.pick_cause(s, goal, b, P)
            if self.boost > P[a, b]:
                self.raise_belief(a, b, P[a, b])
                P = link_probs(self)
        self.queue = self.prepare(a, P) + [b]
        self.pending = (a, b, float(P[a, b]))

    def observe(self, s, k, s_next, goal):
        """Update the belief, count the pair (prev, k), and judge a pending test if it happened."""
        prev = self.memory[0]
        super().observe(s, k, s_next, goal)
        if prev >= 0:
            self.count[prev, k] += 1
        if self.pending is not None:
            a, b, before = self.pending
            if k == b and prev == a:
                after = float(link_probs(self)[a, b])
                self.test_log.append({"a": a, "b": b, "before": before, "after": after})
                self.pending = None
                if after > before and after <= 0.5 and self.count[a, b] < self.max_tests:
                    self.hot = (a, b)
                else:
                    self.hot = None
        if goal_distance(s_next, goal, self.variables) == 0:
            self.fails = -1
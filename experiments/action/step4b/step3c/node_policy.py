"""Node policy: guesses single and double conditions from action links, then plans through the learned needs."""
import numpy as np

from conditions import EvidenceCache, ages, in_order, learn, learn_durations, route
from packet_policy import PacketPolicy
from tied_refute import tied_pred
from world import goal_distance


def guess_candidates(guess, ids):
    """Sorted list of unique (k, alt): single (a,) and double (q, p), (p, q) candidates from the guess."""
    index = {id_: i for i, id_ in enumerate(ids)}
    out = set()
    for cond in guess:
        for b in cond["to"]:
            if b not in index:
                continue
            for a in cond["from"]:
                if a != b and a in index:
                    out.add((index[b], (index[a],)))
    for i1, c1 in enumerate(guess):
        for c2 in guess[i1 + 1:]:
            for b in set(c1["to"]) & set(c2["to"]):
                if b not in index:
                    continue
                for q in c1["from"]:
                    for p in c2["from"]:
                        if q in index and p in index and len({q, p, b}) == 3:
                            out.add((index[b], (index[q], index[p])))
                            out.add((index[b], (index[p], index[q])))
    return sorted(out)


def guess_need(cands):
    """Dict action -> list of single alternatives, in the order of cands."""
    need = {}
    for k, alt in cands:
        if len(alt) == 1:
            need.setdefault(k, []).append(alt)
    return need


def guard(k, need, done, dur=None):
    """Actions to do before k so it can be done in order: route plus k."""
    r = route(k, need, ages(done), dur=dur)
    return r + [k] if r is not None else [k]


class NodePolicy(PacketPolicy):
    """PacketPolicy that learns condition needs from failures and plans actions that satisfy them."""

    def __init__(self, *args, conditions=None, guess_index=0, from_packets=False, start="empty", use_guard=True, raise_double=True,
                 consistent_learn=False, learn_duration=False, wait_probes=False, probe_every=4, probe_max=6,
                 probe_gaps=(1, 2, 3), dur_bf=1.0, dur_hyst=False, **kwargs):
        super().__init__(*args, **kwargs)
        if guess_index == "all":
            self.cand = sorted(set().union(*(guess_candidates(g, self.ids) for g in conditions["guesses"])))
        else:
            self.cand = guess_candidates(conditions["guesses"][guess_index], self.ids) if conditions is not None else []
        self.from_packets = from_packets
        self.packet_cand_log = []
        self.need = guess_need(self.cand) if start == "guess" else {}
        self.done = ()
        self.nqueue = []
        self.need_log = []
        self.ev_cache = EvidenceCache()                             # rows of Evidence already built (exact)
        self.consistent_learn = consistent_learn                    # True: no add/drop oscillation in learn()
        self.learn_duration = learn_duration                        # True: learn how long each condition lasts
        self.dur = {}
        self.dur_log = []
        self.wait_probes = wait_probes                              # True: queue waiting trials on purpose
        self.probe_every = probe_every                              # start a probe every probe_every attempts
        self.probe_max = probe_max                                  # probes per preparation action
        self.probe_gaps = tuple(probe_gaps)                         # neutral actions between prep and action
        self.dur_bf = dur_bf                                        # Bayes factor a duration must beat d = 1 by
        self.dur_hyst = dur_hyst                                    # True: ... must beat the current d by
        self.probing = False                                        # True while a waiting trial is being followed
        self.probe_count = {}                                       # probes done per preparation action
        self.probe_log = []                                         # record of the waiting trials started
        self.probe_done = 0                                         # waiting trials followed to the end
        self.probe_rng = np.random.default_rng(kwargs.get("seed", 0) + 5)
        self.raise_double = raise_double                            # False: double alternatives are left to the guard
        self.use_guard = use_guard                                  # False: the nodes only raise the planner's belief

    def start_episode(self, s, goal):
        """Reset the episode, learn from the previous attempts, then raise the links of the new need."""
        super().start_episode(s, goal)
        if self.from_packets:
            self.add_packet_candidates()
        if len(self.history) > 1:
            new = learn(self.history, self.need, self.K, self.expected(), self.cand, z_link=self.z_link,
                        cache=self.ev_cache, consistent=self.consistent_learn, dur=self.dur)
            if new != self.need:
                self.need_log.append({"attempt": len(self.history) - 1,
                                      "need": {self.ids[k]: [[self.ids[a] for a in alt] for alt in alts]
                                               for k, alts in new.items()}})
                self.need = new
            if self.learn_duration:
                new_dur = learn_durations(self.history, self.need, self.K, self.expected(), self.dur,
                                          cache=self.ev_cache, min_log_bf=float(np.log(self.dur_bf)),
                                          against_current=self.dur_hyst)
                if new_dur != self.dur:
                    self.dur_log.append({"attempt": len(self.history) - 1,
                                         "dur": {self.ids[a]: d for a, d in sorted(new_dur.items())}})
                    self.dur = new_dur
            self.raise_links()
        self.done = ()
        self.nqueue = []
        self.probing = False
        if self.learn_duration and self.wait_probes and len(self.history) > 1 \
                and (len(self.history) - 1) % self.probe_every == 0:
            self.start_probe()

    def start_probe(self):
        """Queue a waiting trial: the preparation of an action, some neutral actions, then the action.
        Returns the sequence, or None when no target or no enough neutral actions."""
        preps = {alt[-1] for alts in self.need.values() for alt in alts}
        targets = [(k, alt[-1]) for k in sorted(self.need) for alt in self.need[k]
                   if len(alt) == 1 and self.probe_count.get(alt[0], 0) < self.probe_max]
        if not targets:
            return None
        k, a = min(targets, key=lambda t: self.probe_count.get(t[1], 0))
        n = self.probe_count.get(a, 0)
        g = self.probe_gaps[n % len(self.probe_gaps)]
        pool = [j for j in range(self.K) if j not in (a, k) and j not in self.need and j not in preps]
        if len(pool) < g:
            return None
        fill = [int(j) for j in self.probe_rng.choice(pool, size=g, replace=False)]
        seq = guard(a, self.need, (), self.dur) + fill + [k]
        self.nqueue = [int(j) for j in seq]
        self.probing = True
        self.probe_count[a] = n + 1
        self.probe_log.append({"attempt": len(self.history) - 1, "prep": self.ids[a], "action": self.ids[k], "gap": g})
        return seq

    def add_packet_candidates(self):
        """Every consecutive pair (a, b) of every packet in self.packets becomes the single candidate (b, (a,))
        if it is not already in self.cand; self.cand stays a sorted list without repeats. Returns the list of the
        candidates added (as tuples)."""
        added = []
        for packet in sorted(self.packets):
            for a, b in zip(packet, packet[1:]):
                c = (b, (a,))
                if c not in self.cand:
                    self.cand.append(c)
                    added.append(c)
        self.cand = sorted(self.cand)
        added = sorted(added)
        if added:
            self.packet_cand_log.append({"attempt": len(self.history) - 1,
                                         "added": [[self.ids[b]] + [self.ids[a] for a in alt] for b, alt in added]})
        return added

    def raise_link(self, a, b):
        """Raise the belief in the linked hypotheses of a packet ending with a, b."""
        x = None
        for l in range(1, 2 * self.K - 1):
            if tied_pred(self.K, b, l) == (a, 2):
                x = l
                break
        if x is None:
            return
        mask = self.li == x
        q = float(self.belief.posterior(b)[mask].sum())
        q = min(max(q, 1e-12), 1 - 1e-12)
        if q < self.trust:
            delta = np.log(self.trust / (1 - self.trust)) - np.log(q / (1 - q))
            self.belief.logpriors[b][mask] += delta
            self.belief.score[b][mask] += delta

    def raise_links(self):
        """Raise the link belief of every alternative of the current need."""
        for k in self.need:
            for alt in self.need[k]:
                if len(alt) == 1 or self.raise_double:
                    self.raise_link(alt[-1], k)

    def act(self, s, goal):
        """Follow the need queue when exploring, else plan through the guard of the planned action."""
        if self.exploring and self.wrong < self.max_wrong:
            return super().act(s, goal)
        if self.nqueue:
            a = int(self.nqueue.pop(0))
            if not self.nqueue and self.probing:
                self.probing = False
                self.probe_done += 1
            return a
        k = super().act(s, goal)
        seq = guard(k, self.need, self.done, self.dur) if self.use_guard else [k]
        self.nqueue = seq[1:]
        return int(seq[0])

    def observe(self, s, k, s_next, goal):
        """Record whether k was in order, update the belief, and clear the queue on a big regression."""
        ok = in_order(int(k), ages(self.done), self.need, self.dur)
        super().observe(s, k, s_next, goal)
        self.done = ((int(k), ok),) + self.done
        if goal_distance(s_next, goal, self.variables) - goal_distance(s, goal, self.variables) > self.margin \
                and not self.probing:
            self.nqueue = []
        if not self.nqueue:
            self.probing = False
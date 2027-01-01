"""SelectorPolicy: before every attempt, Thompson sampling chooses which arm plays (any number of arms);
every arm that is not switched off observes every transition; a losing arm can be switched off."""
import time

import numpy as np

from belief_map import link_probs
from packet_policy import PacketPolicy
from policies import ConjectureUCBPolicy, N_FEAT
from world import goal_distance

ARM_NAMES = ("order", "refute", "nodes", "bandit")
BASE_KEYS = ("eps", "sd_drift", "sd_effect", "depth", "width")


class _SdView:
    """Reads from the order arm's sd, writes to the sd of every structure arm."""

    def __init__(self, sel):
        self.sel = sel

    def __getitem__(self, index):
        return self.sel.arms["order"].sd[index]

    def __setitem__(self, index, value):
        self.sel.set_sd(index, value)


class SelectorPolicy:
    """Holds several arms (order, refute, nodes, bandit); choose() picks the arm that plays the whole attempt
    by Thompson sampling on the success of the attempts, and freeze can switch off a losing arm."""

    def __init__(self, name, variables, ids, texts, rules, answers=None, seed=0, mode="select",
                 arms=("order", "bandit"), prior_weight=4.0, bias=0.05,
                 freeze=False, freeze_p=0.05, freeze_min=3, freeze_draws=400, elect=False, elect_p=0.95,
                 elect_min=10, avoid_noop=False, case_prior=None, packet_memory=None, node_kwargs=None,
                 **packet_kwargs):
        arms = list(arms)
        for a in arms:
            if a not in ARM_NAMES:
                raise ValueError("unknown arm: %r" % (a,))
        if "order" not in arms:
            raise ValueError("arms must contain 'order'")
        if mode != "select" and (mode not in ARM_NAMES or mode not in arms):
            raise ValueError("mode must be 'select' or one of the arms")
        self.name = name
        self.variables = variables
        self.K = len(ids)
        self.mode = mode
        self.arms = {}
        for a in arms:
            if a == "order":
                self.arms["order"] = PacketPolicy(name, variables, ids, texts, rules, answers=answers,
                                                  seed=seed, **packet_kwargs)
            elif a == "refute":
                from tied_refute import TiedRefutePolicy
                base = {k: v for k, v in packet_kwargs.items() if k in BASE_KEYS}
                self.arms["refute"] = TiedRefutePolicy(name, variables, ids, texts, rules, answers=answers,
                                                       seed=seed, **base)
            elif a == "nodes":
                from node_learn_policy import NodeLearnPolicy
                self.arms["nodes"] = NodeLearnPolicy(name, variables, ids, texts, rules, answers=answers,
                                                    seed=seed, **(node_kwargs or {}), **packet_kwargs)
        # the bandit arm is added by the mean_effect setter
        self.arm_names = arms
        self.active = list(arms)
        self.plays = {a: 0 for a in arms}
        self.wins = {a: 0 for a in arms}
        self.current = None
        self.last_state = None
        self.goal = None
        self.last_q = None
        self.choice_log = []
        self.observe_ms = []
        self.freeze_log = []
        self.elect_log = []
        self.prior_weight = prior_weight
        self.bias = bias
        self.freeze = freeze
        self.freeze_p = freeze_p
        self.freeze_min = freeze_min
        self.freeze_draws = freeze_draws
        self.elect = elect
        self.elect_p = elect_p
        self.elect_min = elect_min
        self.avoid_noop = avoid_noop
        self.case_prior = case_prior or {}
        self.packet_memory = packet_memory
        self.rng = np.random.default_rng(seed + 1)
        self.frng = np.random.default_rng(seed + 2)
        self.noop = set()
        self.noop_avoided = 0
        self.noop_rng = np.random.default_rng(seed + 4)

    def _structure(self):
        """Every arm except the bandit."""
        return [p for a, p in self.arms.items() if a != "bandit"]

    @property
    def mean_effect(self):
        return self.arms["order"].mean_effect

    @mean_effect.setter
    def mean_effect(self, value):
        for p in self._structure():
            p.mean_effect = value
        eff = np.asarray(value, dtype=float)                 # shape (K, number of variables)
        M0 = np.zeros((self.K * N_FEAT, len(self.variables)))
        for k in range(self.K):
            M0[k * N_FEAT] = eff[k]
        self.bandit = ConjectureUCBPolicy(self.K, self.variables, lambda st, M0=M0: (M0, 0.0))
        self.bandit.new_partner()
        if "bandit" in self.arm_names:
            self.arms["bandit"] = self.bandit

    @property
    def sd(self):
        """A view of the order arm's sd: writing an item (p.sd[6] = 1.0, as the runners do) writes it on every
        structure arm."""
        return _SdView(self)

    def set_sd(self, index, value):
        """Set the standard deviation of index on every structure arm."""
        for p in self._structure():
            p.sd[index] = value

    @property
    def tau(self):
        return getattr(self.arms["order"], "tau", 1.0)

    @tau.setter
    def tau(self, value):
        for p in self._structure():
            p.tau = value

    @property
    def chance(self):
        return getattr(self.arms["order"], "chance", 0.0)

    @chance.setter
    def chance(self, value):
        for p in self._structure():
            p.chance = value

    @property
    def width(self):
        return getattr(self.arms["order"], "width", 8)

    @width.setter
    def width(self, value):
        for p in self._structure():
            p.width = value

    def __getattr__(self, attr):
        order = self.__dict__.get("arms", {}).get("order")
        if order is None:
            raise AttributeError(attr)
        return getattr(order, attr)

    def new_partner(self):
        """Reset every arm and the choice counters."""
        if "bandit" in self.arm_names and "bandit" not in self.arms:
            raise RuntimeError("set mean_effect before new_partner")
        for p in self.arms.values():
            p.new_partner()
        self.plays = {a: 0 for a in self.arm_names}
        self.wins = {a: 0 for a in self.arm_names}
        self.active = list(self.arm_names)
        self.current = None
        self.last_state = None
        self.noop = set()
        if self.packet_memory:
            index = {name: i for i, name in enumerate(self.arms["order"].ids)}
            packs = {tuple(index[n] for n in p) for p in self.packet_memory if len(p) >= 2
                     and all(n in index for n in p)}
            for name in ("order", "nodes"):
                if name in self.arms:
                    self.arms[name].packets |= packs

    def order_score(self):
        """How much the order arm believes that some action works only right after another, in [0, 1]."""
        order = self.arms["order"]
        if order.belief is None:
            return 0.5
        P = link_probs(order)
        m = np.array([min(1.0, P[:, b].sum()) for b in range(self.K)])
        return float(np.mean(m))

    def arm_prior(self, arm, q):
        """The (a, b) of the Beta prior of an arm at order score q."""
        w = self.prior_weight
        if arm == "bandit":
            return (1 + w * (1 - q), 1 + w * q)
        return (1 + w * q, 1 + w * (1 - q))

    def choose(self):
        """Thompson sampling on the success of the attempts, with an order-score prior; returns an arm name."""
        if self.mode != "select":
            self.last_q = None
            return self.mode
        q = self.order_score()
        self.last_q = q
        best = None
        best_t = None
        for arm in self.active:
            a, b = self.arm_prior(arm, q)
            cw, cp = self.case_prior.get(arm, (0.0, 0.0))
            t = self.rng.beta(a + self.wins[arm] + cw, b + self.plays[arm] - self.wins[arm] + (cp - cw))
            if arm == "order":
                t += self.bias
            if best is None or t > best_t:
                best, best_t = arm, t
        return best

    def settle(self):
        """Record whether the current attempt reached the goal, then forget which arm played it; maybe freeze."""
        if self.current is not None and self.last_state is not None:
            ok = goal_distance(self.last_state, self.goal, self.variables) == 0
            self.plays[self.current] += 1
            self.wins[self.current] += int(ok)
            self.choice_log[-1]["success"] = int(ok)
        self.current = None
        if self.freeze:
            self.maybe_freeze()
        if self.elect:
            self.maybe_elect()

    def p_best(self):
        """{arm: probability of being the best} over the active arms: draw the same Betas as choose() with
        self.frng, in the same order, and count the argmax."""
        q = self.order_score()
        draws = []
        for arm in self.active:
            a, b = self.arm_prior(arm, q)
            cw, cp = self.case_prior.get(arm, (0.0, 0.0))
            d = self.frng.beta(a + self.wins[arm] + cw, b + self.plays[arm] - self.wins[arm] + (cp - cw),
                               size=self.freeze_draws)
            if arm == "order":
                d = d + self.bias
            draws.append(d)
        M = np.stack(draws, axis=0)
        best = np.argmax(M, axis=0)
        return {arm: float(np.mean(best == i)) for i, arm in enumerate(self.active)}

    def maybe_freeze(self):
        """Switch off arms that rarely win: draw the same Betas as choose() with self.frng and compare."""
        if self.mode != "select" or len(self.active) < 2:
            return
        pb = self.p_best()
        for i, arm in enumerate(list(self.active)):
            p_best = pb[arm]
            if p_best < self.freeze_p and self.plays[arm] >= self.freeze_min and len(self.active) > 1:
                self.active.remove(arm)
                self.freeze_log.append({"attempt": len(self.choice_log), "arm": arm, "p_best": p_best})

    def maybe_elect(self):
        """Make one very probably best arm the only active arm: the others stop playing and learning."""
        if self.mode != "select" or len(self.active) < 2:
            return
        pb = self.p_best()
        for arm in self.active:
            if pb[arm] >= self.elect_p and self.plays[arm] >= self.elect_min:
                self.active = [arm]
                self.elect_log.append({"attempt": len(self.choice_log), "arm": arm, "p_best": pb[arm]})
                return

    def start_episode(self, s, goal):
        """Settle the previous attempt, reset the active arms, and choose the arm of this attempt."""
        self.settle()
        self.noop = set()
        for arm in self.active:
            self.arms[arm].start_episode(s, goal)
        self.current = self.choose()
        self.choice_log.append({"arm": self.current, "q": self.last_q, "success": None})
        self.last_state = np.asarray(s, dtype=float).copy()
        self.goal = goal

    def act(self, s, goal):
        """The action of the arm chosen for this attempt; with avoid_noop, a repeated noop is replaced."""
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

    def observe(self, s, k, s_next, goal):
        """Every active arm observes every transition; time the updates together."""
        t0 = time.perf_counter()
        for arm in self.active:
            self.arms[arm].observe(s, k, s_next, goal)
        self.observe_ms.append(1000 * (time.perf_counter() - t0))
        self.last_state = np.asarray(s_next, dtype=float).copy()
        if self.avoid_noop:
            if np.allclose(np.asarray(s, dtype=float), np.asarray(s_next, dtype=float), atol=1e-9):
                self.noop.add(int(k))
            else:
                self.noop = set()
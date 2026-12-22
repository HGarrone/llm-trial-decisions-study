"""SelectorPolicy: before every attempt, Thompson sampling chooses which arm plays (packets or conjecture-ucb);
both arms observe every transition."""
import time

import numpy as np

from belief_map import link_probs
from packet_policy import PacketPolicy
from policies import ConjectureUCBPolicy, N_FEAT
from world import goal_distance


class SelectorPolicy:
    """Holds an order arm (PacketPolicy) and a bandit arm (ConjectureUCBPolicy); choose() picks the arm that
    plays the whole attempt, settle() records whether it reached the goal."""

    def __init__(self, name, variables, ids, texts, rules, answers=None, seed=0, mode="select",
                 prior_weight=4.0, bias=0.05, **packet_kwargs):
        self.order = PacketPolicy(name, variables, ids, texts, rules, answers=answers, seed=seed,
                                  **packet_kwargs)
        self.name = name
        self.variables = variables
        self.K = len(ids)
        if mode not in ("select", "order", "bandit"):
            raise ValueError("mode must be one of 'select', 'order', 'bandit'")
        self.mode = mode
        self.prior_weight = prior_weight
        self.bias = bias
        self.bandit = None
        self.rng = np.random.default_rng(seed + 1)
        self.plays = {"order": 0, "bandit": 0}
        self.wins = {"order": 0, "bandit": 0}
        self.current = None
        self.last_state = None
        self.goal = None
        self.last_q = None
        self.choice_log = []
        self.observe_ms = []

    @property
    def mean_effect(self):
        return self.order.mean_effect

    @mean_effect.setter
    def mean_effect(self, value):
        self.order.mean_effect = value
        eff = np.asarray(value, dtype=float)                 # shape (K, number of variables)
        M0 = np.zeros((self.K * N_FEAT, len(self.variables)))
        for k in range(self.K):
            M0[k * N_FEAT] = eff[k]
        self.bandit = ConjectureUCBPolicy(self.K, self.variables, lambda st, M0=M0: (M0, 0.0))
        self.bandit.new_partner()

    @property
    def sd(self):
        return self.order.sd

    @property
    def tau(self):
        return getattr(self.order, "tau", 1.0)

    @tau.setter
    def tau(self, value):
        self.order.tau = value

    @property
    def chance(self):
        return getattr(self.order, "chance", 0.0)

    @chance.setter
    def chance(self, value):
        self.order.chance = value

    @property
    def width(self):
        return getattr(self.order, "width", 8)

    @width.setter
    def width(self, value):
        self.order.width = value

    def __getattr__(self, attr):
        order = self.__dict__.get("order")
        if order is None:
            raise AttributeError(attr)
        return getattr(order, attr)

    def new_partner(self):
        """Reset both arms and the choice counters."""
        self.order.new_partner()
        if self.bandit is None:
            raise RuntimeError("set mean_effect before new_partner")
        self.bandit.new_partner()
        self.plays = {"order": 0, "bandit": 0}
        self.wins = {"order": 0, "bandit": 0}
        self.current = None
        self.last_state = None

    def order_score(self):
        """How much the order arm believes that some action works only right after another, in [0, 1]."""
        if self.order.belief is None:
            return 0.5
        P = link_probs(self.order)
        m = np.array([min(1.0, P[:, b].sum()) for b in range(self.K)])
        return float(np.mean(m))

    def settle(self):
        """Record whether the current attempt reached the goal, then forget which arm played it."""
        if self.current is not None and self.last_state is not None:
            ok = goal_distance(self.last_state, self.goal, self.variables) == 0
            self.plays[self.current] += 1
            self.wins[self.current] += int(ok)
            self.choice_log[-1]["success"] = int(ok)
        self.current = None

    def choose(self):
        """Thompson sampling on the success of the attempts, with an order-score prior; returns an arm name."""
        if self.mode == "order":
            self.last_q = None
            return "order"
        if self.mode == "bandit":
            self.last_q = None
            return "bandit"
        q = self.order_score()
        self.last_q = q
        w = self.prior_weight
        to = self.rng.beta(1 + w * q + self.wins["order"],
                           1 + w * (1 - q) + self.plays["order"] - self.wins["order"])
        tb = self.rng.beta(1 + w * (1 - q) + self.wins["bandit"],
                           1 + w * q + self.plays["bandit"] - self.wins["bandit"])
        return "bandit" if tb > to + self.bias else "order"

    def start_episode(self, s, goal):
        """Settle the previous attempt, reset both arms, and choose the arm of this attempt."""
        self.settle()
        self.order.start_episode(s, goal)
        self.bandit.start_episode(s, goal)
        self.current = self.choose()
        self.choice_log.append({"arm": self.current, "q": self.last_q, "success": None})
        self.last_state = np.asarray(s, dtype=float).copy()
        self.goal = goal

    def act(self, s, goal):
        """The action of the arm chosen for this attempt."""
        return int(self.order.act(s, goal)) if self.current == "order" else int(self.bandit.act(s, goal))

    def observe(self, s, k, s_next, goal):
        """Both arms observe every transition; time both updates."""
        t0 = time.perf_counter()
        self.order.observe(s, k, s_next, goal)
        self.bandit.observe(s, k, s_next, goal)
        self.observe_ms.append(1000 * (time.perf_counter() - t0))
        self.last_state = np.asarray(s_next, dtype=float).copy()
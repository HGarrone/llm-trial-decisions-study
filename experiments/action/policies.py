"""
Policies that choose the next action for a partner, for the decisions-by-trial experiment.

Every policy has a `name` and four methods: new_partner() forgets everything learned about the previous partner;
start_episode(s, goal) is called at the start of every episode; act(s, goal) returns the index of the action;
observe(s, k, s_next, goal) receives the outcome of the trial. `goal` is a goal dict of effects.json.

  random             a random action
  forecast           Bayesian forecaster with an empty prior, Thompson sampling (no LLM)
  linucb             classic contextual bandit on the reduction of the distance to the goal (no LLM, model free)
  llm-zero           DecideKV with the state and the goal only
  llm-history        DecideKV with the raw history of the trials in the state
  llm-evidence       DecideKV with the forecaster's predictions for the actions tried so far in the state
  conjecture         forecaster whose prior is the LLM's conjecture of every effect (Score questions), Thompson
  conjecture-analogy as conjecture, with the intercepts of similar actions correlated (text embeddings)
  oracle             the true expected effects, greedy (upper bound)
"""
import time

import numpy as np

from learners import N_FEAT, JointBayesLinear, LinUCB, features
from world import goal_distance, goal_text, state_text

LEVELS = (-2.5, -1.0, 0.0, 1.0, 2.5)
WORDS = ("decreases a lot", "decreases a little", "does not change", "increases a little", "increases a lot")
TASK = "You act with a partner whose state you see. Choose the action that brings the partner closest to the goal."
QUESTION = "Which action should you take now?"
HISTORY = 16
RECENT = []        # texts of the last actions of the current episode, most recent first (set by run.py)
SHOW_RECENT = 0    # how many of them situation() writes (0: none; the chain world uses 4)


def predicted_states(s, delta):
    """The states predicted from s for every action, given the changes delta (K x 5), clipped to 0-10."""
    return np.clip(np.asarray(s, dtype=np.float64)[None, :] + delta, 0.0, 10.0)


def situation(s, goal, variables):
    """The first lines of every state given to DecideKV: the partner, the goal and, in the chain world, the last
    actions of the episode (most recent first)."""
    text = f"Partner: {state_text(s, variables)}.\nGoal: {goal_text(goal)}."
    if SHOW_RECENT and RECENT:
        text += "\nYour last actions (most recent first): " + "; ".join(RECENT[:SHOW_RECENT]) + "."
    return text


def conjecture(kv, texts, variables, s):
    """The LLM's conjecture of the change of every variable for every action, from the state s: a prior mean for
    JointBayesLinear (intercepts only) and the time taken in ms. The levels are described in words and every option
    list stays first in the prompt (order="options"): on a probe of 30 effects this agreed with the true signs far
    more often than numeric levels or the state-first order."""
    qs = {}
    for k, t in enumerate(texts):
        for v in variables:
            text = f"If you {t} now, how does the partner's {v} change?"
            qs[f"{k}|{v}"] = {"type": "score", "instructions": text, "criteria": [f"the {v} {w}" for w in WORDS]}
    t0 = time.perf_counter()
    r = kv.decide(f"Partner: {state_text(s, variables)}.", qs, order="options")
    ms = 1000 * (time.perf_counter() - t0)
    M0 = np.zeros((len(texts) * N_FEAT, len(variables)))
    for key, ans in r.answers.items():
        k, v = key.split("|")
        p = ans.probabilities
        M0[int(k) * N_FEAT, variables.index(v)] = sum(LEVELS[int(lv)] * float(q) for lv, q in p.items())
    return M0, ms


class RandomPolicy:
    """A random action."""
    name = "random"

    def __init__(self, n_actions, seed):
        self.K = n_actions
        self.rng = np.random.default_rng(seed)

    def new_partner(self):
        pass

    def start_episode(self, s, goal):
        pass

    def observe(self, s, k, s_next, goal):
        pass

    def act(self, s, goal):
        return int(self.rng.integers(self.K))


class ForecastPolicy:
    """Thompson sampling on a JointBayesLinear forecaster; the prior is empty, or the LLM's conjecture made at the
    first episode with each partner (optionally with a similarity matrix between actions)."""
    name = "forecast"

    def __init__(self, name, n_actions, variables, seed, conjecturer=None, similarity=None):
        self.name = name
        self.n_actions = n_actions
        self.variables = variables
        self.rng = np.random.default_rng(seed)
        self.model = None
        self.conjecturer = conjecturer
        self.similarity = similarity
        self.conj_ms = []

    def new_partner(self):
        self.model = None

    def start_episode(self, s, goal):
        if self.model is None:
            if self.conjecturer is None:
                M0 = None
            else:
                M0, ms = self.conjecturer(s)
                self.conj_ms.append(ms)
            self.model = JointBayesLinear(self.n_actions, prior_mean=M0, similarity=self.similarity)

    def act(self, s, goal):
        pred = predicted_states(s, self.model.sample(s, self.rng))
        d = [goal_distance(p, goal, self.variables) for p in pred]
        return int(np.argmin(d))

    def observe(self, s, k, s_next, goal):
        self.model.observe(s, k, s_next)


class LinUCBPolicy:
    """Classic contextual bandit on the reduction of the distance to the goal (no LLM, model free)."""
    name = "linucb"

    def __init__(self, n_actions, variables, alpha=1.0):
        self.n_actions = n_actions
        self.variables = variables
        self.alpha = alpha
        self.bandit = None

    def context(self, s, goal):
        """[phi(s), gap / 10]: gap is the signed missing amount of every goal variable (0 for the others)."""
        gap = np.zeros(len(self.variables))
        for v, op, thr in goal["conds"]:
            i = self.variables.index(v)
            gap[i] = max(0.0, thr - s[i]) if op == ">=" else -max(0.0, s[i] - thr)
        return np.concatenate([features(s), gap / 10.0])

    def new_partner(self):
        self.bandit = LinUCB(self.n_actions, N_FEAT + len(self.variables), self.alpha)

    def start_episode(self, s, goal):
        pass

    def act(self, s, goal):
        return self.bandit.choose(self.context(s, goal))

    def observe(self, s, k, s_next, goal):
        r = goal_distance(s, goal, self.variables) - goal_distance(s_next, goal, self.variables)
        self.bandit.update(k, self.context(s, goal), r)


class LLMPolicy:
    """DecideKV chooses the action; mode "zero" (state and goal), "history" (the last HISTORY trials with this
    partner) or "evidence" (the predictions of an empty-prior forecaster for the actions tried so far)."""
    def __init__(self, idx, texts, variables, mode):
        self.idx = idx
        self.texts = texts
        self.variables = variables
        self.mode = mode
        self.name = "llm-" + mode
        self.trials = []
        self.model = None

    def new_partner(self):
        self.trials = []
        self.model = JointBayesLinear(len(self.texts))

    def start_episode(self, s, goal):
        pass

    def state(self, s, goal):
        """The state given to DecideKV."""
        text = situation(s, goal, self.variables)
        if self.mode == "history" and self.trials:
            lines = []
            for s0, k, s1 in self.trials[-HISTORY:]:
                lines.append(f"- {self.texts[k]}: " + ", ".join(
                    f"{v} {a:.1f}->{b:.1f}" for v, a, b in zip(self.variables, s0, s1)))
            text += "\nYour past trials with this partner (oldest first):\n" + "\n".join(lines)
        if self.mode == "evidence" and self.model.n.sum() > 0:
            mean, sd = self.model.predict(s)
            lines = []
            for k in range(len(self.texts)):
                if self.model.n[k] > 0:
                    lines.append(f"- {self.texts[k]} (tried {self.model.n[k]} times): " + ", ".join(
                        f"{v} {m:+.1f}" for v, m in zip(self.variables, mean[k])) + f" (+- {sd[k]:.1f})")
            head = "\nWhat your trials with this partner predict now for the actions tried so far:\n"
            text += head + "\n".join(lines)
        return text

    def act(self, s, goal):
        return self.texts.index(self.idx.choose(self.state(s, goal)).choice)

    def observe(self, s, k, s_next, goal):
        self.trials.append((np.array(s, dtype=np.float64), k, np.array(s_next, dtype=np.float64)))
        self.model.observe(s, k, s_next)


class OraclePolicy:
    """Greedy on the true expected effects of the current partner (set `partner` before each partner)."""
    name = "oracle"

    def __init__(self, variables):
        self.variables = variables
        self.partner = None

    def new_partner(self):
        pass

    def start_episode(self, s, goal):
        pass

    def observe(self, s, k, s_next, goal):
        pass

    def act(self, s, goal):
        n = len(self.partner.texts)
        d = [goal_distance(self.partner.expected(s, k), goal, self.variables) for k in range(n)]
        return int(np.argmin(d))


class OptimisticForecastPolicy:
    """Like ForecastPolicy, but explores by optimism instead of Thompson sampling: the score of an action is the
    distance to the goal of its predicted (mean) state minus beta times the standard deviation of the prediction."""

    def __init__(self, name, n_actions, variables, conjecturer=None, similarity=None, beta=1.0):
        self.name = name
        self.n_actions = n_actions
        self.variables = variables
        self.conjecturer = conjecturer
        self.similarity = similarity
        self.beta = beta
        self.model = None
        self.conj_ms = []

    def new_partner(self):
        self.model = None

    def start_episode(self, s, goal):
        if self.model is None:
            M0 = None
            if self.conjecturer is not None:
                M0, ms = self.conjecturer(s)
                self.conj_ms.append(ms)
            self.model = JointBayesLinear(self.n_actions, prior_mean=M0, similarity=self.similarity)

    def act(self, s, goal):
        mean, sd = self.model.predict(s)
        pred = predicted_states(s, mean)
        score = [goal_distance(p, goal, self.variables) - self.beta * sd[k] for k, p in enumerate(pred)]
        return int(np.argmin(score))

    def observe(self, s, k, s_next, goal):
        self.model.observe(s, k, s_next)


class ConjectureUCBPolicy:
    """LinUCB that starts from the LLM's conjecture: the prior reward of an action is the reduction of the distance
    to the goal predicted by the conjectured effects, and the bandit learns only the correction (optimistic)."""

    name = "conjecture-ucb"

    def __init__(self, n_actions, variables, conjecturer, alpha=1.0):
        self.n_actions = n_actions
        self.variables = variables
        self.conjecturer = conjecturer
        self.alpha = alpha
        self.bandit = None
        self.effects = None
        self.conj_ms = []

    def context(self, s, goal):
        gap = np.zeros(len(self.variables))
        for v, op, thr in goal["conds"]:
            i = self.variables.index(v)
            gap[i] = max(0.0, thr - s[i]) if op == ">=" else -max(0.0, s[i] - thr)
        return np.concatenate([features(s), gap / 10.0])

    def prior_reward(self, s, goal):
        """The reduction of the distance to the goal that the conjectured effects predict for every action."""
        d = goal_distance(s, goal, self.variables)
        pred = predicted_states(s, self.effects)
        return np.array([d - goal_distance(p, goal, self.variables) for p in pred])

    def new_partner(self):
        self.bandit = LinUCB(self.n_actions, N_FEAT + len(self.variables), self.alpha)
        self.effects = None

    def start_episode(self, s, goal):
        if self.effects is None:
            M0, ms = self.conjecturer(s)
            self.conj_ms.append(ms)
            self.effects = np.asarray(M0, dtype=np.float64)[::N_FEAT]

    def act(self, s, goal):
        return self.bandit.choose(self.context(s, goal), offset=self.prior_reward(s, goal))

    def observe(self, s, k, s_next, goal):
        r = goal_distance(s, goal, self.variables) - goal_distance(s_next, goal, self.variables)
        self.bandit.update(k, self.context(s, goal), r - self.prior_reward(s, goal)[k])


class FewShotLLMPolicy:
    """DecideKV chooses the action; the state holds, as few-shot examples, the M trials with this partner that
    brought it closer to their goal and are most similar to the current situation (same goal variables first, then
    the nearest state). Failed trials are never shown."""
    name = "llm-fewshot"

    def __init__(self, idx, texts, variables, m=4):
        self.idx = idx
        self.texts = texts
        self.variables = variables
        self.m = m
        self.good = []

    def new_partner(self):
        self.good = []

    def start_episode(self, s, goal):
        pass

    def observe(self, s, k, s_next, goal):
        gain = goal_distance(s, goal, self.variables) - goal_distance(s_next, goal, self.variables)
        if gain > 0.05:
            self.good.append((np.array(s, dtype=np.float64), goal, k, float(gain)))

    def examples(self, s, goal):
        """The M most similar positive trials."""
        keys = sorted({c[0] for c in goal["conds"]})
        def rank(item):
            g_vars = sorted({c[0] for c in item[1]["conds"]})
            return (0 if g_vars == keys else 1, float(np.linalg.norm(item[0] - np.asarray(s, dtype=np.float64))))
        return sorted(self.good, key=rank)[:self.m]

    def state(self, s, goal):
        """The state given to DecideKV."""
        text = situation(s, goal, self.variables)
        ex = self.examples(s, goal)
        if ex:
            lines = [f"- partner: {state_text(s0, self.variables)}; goal: {goal_text(g0)} -> you chose: "
                     f"{self.texts[k]}; it brought the partner {gain:.1f} closer to that goal"
                     for s0, g0, k, gain in ex]
            head = "\nExamples of actions that worked with this partner in similar situations:\n"
            text += head + "\n".join(lines)
        return text

    def act(self, s, goal):
        return self.texts.index(self.idx.choose(self.state(s, goal)).choice)



class DigestLLMPolicy:
    """DecideKV chooses the action; the state holds, for every action tried with this partner, how much closer to the
    goal (or further) the forecaster predicts it would bring the partner now. Actions are listed in the shown order,
    not sorted."""
    name = "llm-digest"

    def __init__(self, idx, texts, variables):
        self.idx = idx
        self.texts = texts
        self.variables = variables
        self.model = None

    def new_partner(self):
        self.model = JointBayesLinear(len(self.texts))

    def start_episode(self, s, goal):
        pass

    def observe(self, s, k, s_next, goal):
        self.model.observe(s, k, s_next)

    def state(self, s, goal):
        """The state given to DecideKV."""
        text = situation(s, goal, self.variables)
        if self.model.n.sum() > 0:
            mean, _ = self.model.predict(s)
            pred = predicted_states(s, mean)
            d = goal_distance(s, goal, self.variables)
            lines = []
            for k in range(len(self.texts)):
                if self.model.n[k] > 0:
                    gain = d - goal_distance(pred[k], goal, self.variables)
                    word = f"about {gain:.1f} closer to" if gain >= 0 else f"about {-gain:.1f} further from"
                    lines.append(f"- {self.texts[k]} (tried {self.model.n[k]} times): brings the partner {word} "
                                 f"the goal")
            text += "\nWhat your trials with this partner predict now:\n" + "\n".join(lines)
        return text

    def act(self, s, goal):
        return self.texts.index(self.idx.choose(self.state(s, goal)).choice)


class ExploreThenLLMPolicy:
    """Hybrid: LinUCB explores for the first `explore` trials with a partner, then DecideKV chooses with the digested
    prediction of a forecaster that has seen every trial (llm-digest)."""
    name = "hybrid-explore"

    def __init__(self, idx, texts, variables, explore=8):
        self.explore = explore
        self.bandit = LinUCBPolicy(len(texts), variables)
        self.llm = DigestLLMPolicy(idx, texts, variables)
        self.trials = 0

    def new_partner(self):
        self.bandit.new_partner()
        self.llm.new_partner()
        self.trials = 0

    def start_episode(self, s, goal):
        self.bandit.start_episode(s, goal)
        self.llm.start_episode(s, goal)

    def act(self, s, goal):
        if self.trials < self.explore:
            return self.bandit.act(s, goal)
        return self.llm.act(s, goal)

    def observe(self, s, k, s_next, goal):
        self.bandit.observe(s, k, s_next, goal)
        self.llm.observe(s, k, s_next, goal)
        self.trials += 1


class OptimisticDigestPolicy:
    """Hybrid: DecideKV chooses among all actions; the state gives, for every action tried, how much closer to the goal
    the forecaster predicts it would bring the partner, and for every action not tried yet how much closer it could
    bring it at best (prediction plus beta standard deviations; the forecaster starts from the LLM's conjecture). The
    optimism makes the LLM explore."""
    name = "hybrid-optimistic-digest"

    def __init__(self, idx, texts, variables, conjecturer, beta=1.0):
        self.idx = idx
        self.texts = texts
        self.variables = variables
        self.conjecturer = conjecturer
        self.beta = beta
        self.model = None
        self.conj_ms = []

    def new_partner(self):
        self.model = None

    def start_episode(self, s, goal):
        if self.model is None:
            M0, ms = self.conjecturer(s)
            self.conj_ms.append(ms)
            self.model = JointBayesLinear(len(self.texts), prior_mean=M0)

    def gains(self, s, goal):
        """Predicted gain (reduction of the distance to the goal) of every action, and its optimistic value."""
        mean, sd = self.model.predict(s)
        pred = predicted_states(s, mean)
        d = goal_distance(s, goal, self.variables)
        gain = np.array([d - goal_distance(p, goal, self.variables) for p in pred])
        return gain, gain + self.beta * sd

    def state(self, s, goal):
        """The state given to DecideKV: every action with its predicted (tried) or best possible (untried) gain."""
        text = situation(s, goal, self.variables)
        gain, opt = self.gains(s, goal)
        lines = []
        for k in range(len(self.texts)):
            if self.model.n[k] > 0:
                say = (f"tried {self.model.n[k]} times: brings the partner about {gain[k]:.1f} "
                       f"closer to the goal") if gain[k] >= 0 else (
                    f"tried {self.model.n[k]} times: takes the partner about "
                    f"{-gain[k]:.1f} further from the goal")
            else:
                say = f"not tried yet: could bring the partner up to {max(opt[k], 0.0):.1f} closer to the goal"
            lines.append(f"- {self.texts[k]} ({say})")
        return text + "\nWhat you know about each action with this partner:\n" + "\n".join(lines)

    def act(self, s, goal):
        return self.texts.index(self.idx.choose(self.state(s, goal)).choice)

    def observe(self, s, k, s_next, goal):
        self.model.observe(s, k, s_next)


class ShortlistLLMPolicy:
    """Hybrid: an optimistic forecaster proposes the m actions with the best optimistic score (exploration is in the
    shortlist); DecideKV chooses among them, with the digested prediction of each; the other actions are excluded."""
    name = "hybrid-shortlist"

    def __init__(self, idx, texts, variables, conjecturer=None, beta=1.0, m=3):
        self.idx = idx
        self.texts = texts
        self.variables = variables
        self.conjecturer = conjecturer
        self.beta = beta
        self.m = m
        self.model = None
        self.conj_ms = []

    def new_partner(self):
        self.model = None

    def start_episode(self, s, goal):
        if self.model is None:
            M0 = None
            if self.conjecturer is not None:
                M0, ms = self.conjecturer(s)
                self.conj_ms.append(ms)
            self.model = JointBayesLinear(len(self.texts), prior_mean=M0)

    def shortlist(self, s, goal):
        """The m actions with the smallest optimistic distance to the goal (best first)."""
        mean, sd = self.model.predict(s)
        pred = predicted_states(s, mean)
        score = np.array([goal_distance(p, goal, self.variables) - self.beta * sd[k] for k, p in enumerate(pred)])
        return [int(k) for k in np.argsort(score, kind="stable")[:self.m]]

    def state(self, s, goal, short):
        """The state given to DecideKV: the shortlisted actions with what the forecaster predicts for them."""
        text = situation(s, goal, self.variables)
        mean, _ = self.model.predict(s)
        pred = predicted_states(s, mean)
        d = goal_distance(s, goal, self.variables)
        lines = []
        for k in sorted(short):
            if self.model.n[k] > 0:
                gain = d - goal_distance(pred[k], goal, self.variables)
                say = (f"tried {self.model.n[k]} times: brings the partner about {gain:.1f} closer to the goal"
                       ) if gain >= 0 else (
                    f"tried {self.model.n[k]} times: takes the partner about {-gain:.1f} further from the goal")
            else:
                say = "not tried yet"
            lines.append(f"- {self.texts[k]} ({say})")
        return text + "\nThe actions worth considering now:\n" + "\n".join(lines)

    def act(self, s, goal):
        short = self.shortlist(s, goal)
        excl = [t for k, t in enumerate(self.texts) if k not in short]
        return self.texts.index(self.idx.choose(self.state(s, goal, short), exclude=excl).choice)

    def observe(self, s, k, s_next, goal):
        self.model.observe(s, k, s_next)

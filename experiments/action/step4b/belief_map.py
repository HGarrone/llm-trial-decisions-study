"""A readable map of what TiedRefutePolicy believes: which actions work only right after which, what they do to the
variables, and which runs of actions have been tried. numpy only."""
import numpy as np

from tied_refute import tied_pred


def link_probs(policy):
    """P[a, b] = posterior probability that action b works only right after action a; P[b, b] stays 0."""
    K = policy.K
    P = np.zeros((K, K), dtype=float)
    for b in range(K):
        post = policy.belief.posterior(b)
        sums = np.bincount(policy.li, weights=post, minlength=2 * K - 1)
        for l in range(1, 2 * K - 1):
            pred, _ = tied_pred(K, b, l)
            P[pred, b] += sums[l]
    return P


def mean_effects(policy):
    """E[j, d] = the believed normal effect of action j on variable d, with the sign of the belief's own."""
    K = policy.K
    E = np.zeros((K, len(policy.variables)), dtype=float)
    for j in range(K):
        h = policy.belief.map_index(j)
        ss = policy.belief.sign_scores(j, h)
        for d in range(len(policy.variables)):
            g = 0 if ss[0, d] >= ss[1, d] else 1
            m = (policy.belief.Sigma[j][h, g] @ policy.belief.b[j][h, g][:, d])[6]
            E[j, d] = max(m, 0.0) if g == 0 else min(m, 0.0)
    return E


class BeliefMap:
    """Keeps the links the policy believes in and the action runs tried with them, and renders them as text."""

    def __init__(self, ids, variables, show=0.5, hide=0.2):
        self.ids = list(ids)
        self.variables = list(variables)
        self.show = float(show)
        self.hide = float(hide)
        self.edges = {}
        self.paths = {}

    def update(self, policy):
        """Add edges above show, drop edges below hide, refresh the rest. Returns (added, removed)."""
        P = link_probs(policy)
        added, removed = [], []
        for a in range(len(self.ids)):
            for b in range(len(self.ids)):
                if a == b:
                    continue
                p = float(P[a, b])
                if (a, b) in self.edges:
                    if p < self.hide:
                        del self.edges[(a, b)]
                        removed.append((a, b))
                    else:
                        self.edges[(a, b)] = p
                elif p > self.show:
                    self.edges[(a, b)] = p
                    added.append((a, b))
        return sorted(added), sorted(removed)

    def record(self, actions, success):
        """Count the longest runs of one attempt whose consecutive pairs are edges, in paths."""
        run = []
        for a in list(actions):
            if run and (run[-1], a) in self.edges:
                run.append(a)
            else:
                if len(run) >= 2:
                    self._count(run, success)
                run = [a]
        if len(run) >= 2:
            self._count(run, success)

    def _count(self, run, success):
        entry = self.paths.setdefault(tuple(run), [0, 0])
        entry[0] += 1
        entry[1] += int(success)

    def text(self, effects=None, min_effect=0.3):
        """A readable summary: links by probability, effects above min_effect, and recorded paths."""
        lines = ["Links:"]
        if self.edges:
            for a, b in sorted(self.edges, key=lambda ab: (-self.edges[ab], ab)):
                lines.append("  %s -> %s (%d%%)" % (self.ids[a], self.ids[b], round(self.edges[(a, b)] * 100)))
        else:
            lines.append("  none yet")
        if effects is not None:
            lines.append("Effects:")
            for j in range(len(self.ids)):
                parts = []
                for d, var in enumerate(self.variables):
                    e = float(effects[j][d])
                    if abs(e) >= min_effect:
                        parts.append("%s %+.1f" % (var, e))
                if parts:
                    lines.append("  %s: %s" % (self.ids[j], ", ".join(parts)))
        if self.paths:
            lines.append("Paths:")
            for run in sorted(self.paths, key=lambda t: (-self.paths[t][0], t)):
                times, succ = self.paths[run]
                chain = " -> ".join(self.ids[i] for i in run)
                lines.append("  %s: %d of %d attempts reached the goal" % (chain, succ, times))
        return "\n".join(lines)
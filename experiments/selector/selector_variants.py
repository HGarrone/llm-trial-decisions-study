"""The selector variants measured on every world (arms of selector_policy_n.SelectorPolicy and its options)."""
ALL = ("order", "refute", "nodes", "bandit")
VARIANTS = {
    "sel2": dict(arms=("order", "bandit")),                     # the two-arm selector (as selector_policy.py)
    "sel2f": dict(arms=("order", "bandit"), freeze=True),       # ... switching off the losing arm
    "sel3": dict(arms=("order", "refute", "bandit")),            # packets, refutation, bandit
    "sel4": dict(arms=ALL),                                      # ... and the nodes
    "sel4f": dict(arms=ALL, freeze=True),
    "lock-refute": dict(arms=("order", "refute"), mode="refute"),  # one arm only: checks and missing baselines
    "lock-nodes": dict(arms=("order", "nodes"), mode="nodes"),
}

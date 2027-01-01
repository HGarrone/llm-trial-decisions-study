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
    # nodes improved (2026-12-22): node_extra goes to NodeLearnPolicy
    "nodes-all": dict(arms=("order", "nodes"), mode="nodes", node_extra={"guess_index": "all"}),
    "nodes-all-pk": dict(arms=("order", "nodes"), mode="nodes", node_extra={"guess_index": "all", "from_packets": True}),
    "lock-order": dict(arms=("order",), mode="order"),              # packets alone (final measure on new series)
    "lock-bandit": dict(arms=("order", "bandit"), mode="bandit"),   # conjecture-ucb alone
    "nodes-v2": dict(arms=("order", "nodes"), mode="nodes",         # chosen on the development series (best mean)
                     node_extra={"guess_index": "all", "from_packets": True, "avoid_noop": True}),
    "sel4v2": dict(arms=ALL, node_extra={"guess_index": "all", "from_packets": True, "avoid_noop": True}),
    "nodes-noop": dict(arms=("order", "nodes"), mode="nodes", node_extra={"avoid_noop": True}),
    "nodes-all-noop": dict(arms=("order", "nodes"), mode="nodes", node_extra={"guess_index": "all", "avoid_noop": True}),
    "nodes-all-pk-noop": dict(arms=("order", "nodes"), mode="nodes",
                              node_extra={"guess_index": "all", "from_packets": True, "avoid_noop": True}),
    # selector fixes (2026-12-23): elect the winner (A), no repeat of an action that changed nothing for every arm (C)
    "sel4v2e": dict(arms=ALL, elect=True, node_extra={"guess_index": "all", "from_packets": True, "avoid_noop": True}),
    "sel4v2n": dict(arms=ALL, avoid_noop=True,
                    node_extra={"guess_index": "all", "from_packets": True, "avoid_noop": True}),
    "sel4v2en": dict(arms=ALL, elect=True, avoid_noop=True,
                     node_extra={"guess_index": "all", "from_packets": True, "avoid_noop": True}),
    "lock-order-n": dict(arms=("order",), mode="order", avoid_noop=True),       # packets + no repeat
    "lock-refute-n": dict(arms=("order", "refute"), mode="refute", avoid_noop=True),
    "lock-bandit-n": dict(arms=("order", "bandit"), mode="bandit", avoid_noop=True),
    # consistent learning of the nodes (2026-12-26): add a condition only if the drop rule would keep it
    "nodes-v2c": dict(arms=("order", "nodes"), mode="nodes",
                      node_extra={"guess_index": "all", "from_packets": True, "avoid_noop": True, "consistent_learn": True}),
    "nodes-v2k": dict(arms=("order", "nodes"), mode="nodes",       # ... or keep a condition while it is significant
                      node_extra={"guess_index": "all", "from_packets": True, "avoid_noop": True, "consistent_learn": "keep"}),
    "sel4v2enk": dict(arms=ALL, elect=True, avoid_noop=True,
                      node_extra={"guess_index": "all", "from_packets": True, "avoid_noop": True, "consistent_learn": "keep"}),
    # duration of a condition (2026-12-31): every preparation lasts d in 1..4 actions, learned from the trials
    "nodes-v2d": dict(arms=("order", "nodes"), mode="nodes",
                      node_extra={"guess_index": "all", "from_packets": True, "avoid_noop": True, "learn_duration": True}),
    "sel4v2end": dict(arms=ALL, elect=True, avoid_noop=True,
                      node_extra={"guess_index": "all", "from_packets": True, "avoid_noop": True, "learn_duration": True}),
    # ... corrected (2027-01-01): deliberate waiting trials (prep, 1-3 neutral actions, action) and d > 1 only with a
    # Bayes factor of at least 10 over d = 1
    "nodes-v2w": dict(arms=("order", "nodes"), mode="nodes",
                      node_extra={"guess_index": "all", "from_packets": True, "avoid_noop": True, "learn_duration": True,
                                  "wait_probes": True, "dur_bf": 10.0}),
    "sel4v2enw": dict(arms=ALL, elect=True, avoid_noop=True,
                      node_extra={"guess_index": "all", "from_packets": True, "avoid_noop": True, "learn_duration": True,
                                  "wait_probes": True, "dur_bf": 10.0}),
    # ... with hysteresis: a learned duration changes only if the new d beats the current one by a Bayes factor of 10
    "nodes-v2h": dict(arms=("order", "nodes"), mode="nodes",
                      node_extra={"guess_index": "all", "from_packets": True, "avoid_noop": True, "learn_duration": True,
                                  "wait_probes": True, "dur_bf": 10.0, "dur_hyst": True}),
    "sel4v2enh": dict(arms=ALL, elect=True, avoid_noop=True,
                      node_extra={"guess_index": "all", "from_packets": True, "avoid_noop": True, "learn_duration": True,
                                  "wait_probes": True, "dur_bf": 10.0, "dur_hyst": True}),
    "sel4v2enc": dict(arms=ALL, elect=True, avoid_noop=True,
                      node_extra={"guess_index": "all", "from_packets": True, "avoid_noop": True, "consistent_learn": True}),
}

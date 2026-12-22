"""Print the run4b arguments of every selector variant on the three chain worlds."""
import json, sys
from selector_variants import VARIANTS
BASE = {"ch": {"_answers": "mix_sense_0", "_pairs": "q4_sense_0", "z_link": 2.5, "_conds": "qc_sense"},
        "fr": {"_answers": "mix_sense_0", "_pairs": "q4_sense_0", "z_link": 2.5, "_conds": "qc_sense", "_rules": []},
        "co": {"_world": "effects_cond.json", "_effects": "results/q4_chain_0.json", "_answers": "mix_chain_0",
               "_pairs": "q4_chain_0", "z_link": 2.5, "_conds": "qc_cond"}}
WANT = {"ch": ["sel2f", "sel3", "sel4", "sel4f", "lock-nodes"],
        "fr": ["sel2f", "sel3", "sel4", "sel4f", "lock-refute", "lock-nodes"],
        "co": ["sel2f", "sel3", "sel4", "sel4f", "lock-refute"]}
if __name__ == "__main__":
  w = sys.argv[1]
  for v in WANT[w]:
    kw = dict(BASE[w]); kw.update({k: list(x) if isinstance(x, tuple) else x for k, x in VARIANTS[v].items()})
    kw["node_kwargs"] = {"raise_double": False}
    print(f"{w}3_{v}=selector_policy_n.SelectorPolicy:" + json.dumps(kw, separators=(",", ":")))

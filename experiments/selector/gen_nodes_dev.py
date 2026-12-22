"""run4b arguments of the node variants on a chain world (development)."""
import json, sys
from selector_variants import VARIANTS
from gen_chain import BASE
w = sys.argv[1]
for v in sys.argv[2:] or ("lock-nodes", "nodes-all", "nodes-all-pk", "nodes-all-pk-noop"):
    d = dict(VARIANTS[v]); extra = d.pop("node_extra", {})
    kw = dict(BASE[w]); kw.update({k: list(x) if isinstance(x, tuple) else x for k, x in d.items()})
    kw["node_kwargs"] = {"raise_double": False, **extra}
    print(f"{w}N_{v}=selector_policy_n.SelectorPolicy:" + json.dumps(kw, separators=(",", ":")))

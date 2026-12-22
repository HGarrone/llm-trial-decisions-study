"""an_nodes_v2.py: final measure of the improved nodes (nodes-v2 = all answers + candidates from packets + no
repeat of actions that changed nothing) on new series, against the other methods run in the same job.
Chain worlds: series 700-723 (R4B folder); PAI-Society: series 200-223 (SOC folder). Writes nodes_v2_summary.json."""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R4B = os.environ.get("R4B", os.path.join(HERE, "results"))
SOC = os.environ.get("SOC", os.path.join(HERE, "..", "society", "results"))
METHODS = [("packets", "lock-order"), ("refutation", "lock-refute"), ("conjecture-ucb", "lock-bandit"),
           ("nodes", "lock-nodes"), ("nodes-v2", "nodes-v2"), ("nodes, no-repeat only", "nodes-noop"),
           ("selector 4 arms", "sel4"), ("selector 4 arms, nodes-v2", "sel4v2")]
SINGLE = ["packets", "refutation", "conjecture-ucb", "nodes", "nodes-v2", "nodes, no-repeat only"]


def boot(v, n=4000):
    v = np.asarray(v, float); r = np.random.default_rng(0)
    return 2 * float(np.std([v[r.integers(0, len(v), len(v))].mean() for _ in range(n)]))


def stats(units, res, act):
    o = [x.get("obs_ms") or [] for x in res]
    return {"u": np.asarray(units, float), "act": act,
            "learn": float(np.median([t for l in o for t in l])) if any(o) else None,
            "choice": [c for x in res for c in (x.get("choice") or [])]}


def chain(w):
    out = {}
    for name, lab in METHODS:
        res = sorted(json.load(open(os.path.join(R4B, f"{w}N_{lab}_700.json")))["res"], key=lambda x: x["series"])
        out[name] = stats([np.mean(x["succ"]) for x in res], res, float(np.median([t for x in res for t in x["ms"]])))
    return out


def soc(sc, g):
    out = {}
    for name, lab in METHODS:
        res = json.load(open(os.path.join(SOC, f"society_{sc}_nsel-{lab}_{g}_q4_society_0_200.json")))["res"]
        res = sorted(res, key=lambda x: x["series"])
        out[name] = stats([np.mean([r["success"] for r in x["runs"]]) for x in res], res,
                          float(np.median([t for x in res for r in x["runs"] for t in r["ms"]])))
    return out


cells = [("chain world, rules off", chain("fr")), ("chain world", chain("ch")), ("third world (conditions)", chain("co"))]
for g in ("prize", "shaped"):
    for sc in ("leva_doppia", "masso_pesante", "masso_leva"):
        cells.append((f"PAI-Society {sc}, goal {g}", soc(sc, g)))

summary = []
for cell, c in cells:
    print(f"\n== {cell}")
    rows = {}
    for m, v in c.items():
        t = f"  act {v['act']:.2f} ms" + (f"  learn {v['learn']:.2f} ms/step" if v["learn"] is not None else "")
        print(f"  {m:28s} {100*v['u'].mean():5.1f} +- {100*boot(v['u']):4.1f}{t}")
        rows[m] = {"value": [100 * v["u"].mean(), 100 * boot(v["u"])], "act_ms": v["act"], "learn_ms_step": v["learn"]}
    best = max((m for m in SINGLE if m != "nodes-v2"), key=lambda m: c[m]["u"].mean())
    diffs = {"nodes-v2 - nodes": ("nodes-v2", "nodes"), "nodes-v2 - packets": ("nodes-v2", "packets"),
             f"nodes-v2 - best other single ({best})": ("nodes-v2", best),
             "selector nodes-v2 - selector": ("selector 4 arms, nodes-v2", "selector 4 arms"),
             f"selector nodes-v2 - best other single ({best})": ("selector 4 arms, nodes-v2", best),
             "selector nodes-v2 - nodes-v2": ("selector 4 arms, nodes-v2", "nodes-v2")}
    dd = {}
    for k, (a, b) in diffs.items():
        d = c[a]["u"] - c[b]["u"]
        dd[k] = [100 * d.mean(), 100 * boot(d)]
        print(f"  {k:52s} {100*d.mean():+5.1f} +- {100*boot(d):4.1f}")
    ch = c["selector 4 arms, nodes-v2"]["choice"]
    share = {a: float(np.mean([e["arm"] == a for e in ch])) for a in ("order", "refute", "nodes", "bandit")}
    print("  shares of the selector with nodes-v2: " + " ".join(f"{a} {s:.2f}" for a, s in share.items()))
    summary.append({"cell": cell, "methods": rows, "differences": dd, "shares_sel4v2": share})
json.dump(summary, open(os.path.join(HERE, "nodes_v2_summary.json"), "w"), indent=1)

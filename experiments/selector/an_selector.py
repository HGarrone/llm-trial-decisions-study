"""an_selector.py: the selector against the fixed methods on every world (paired by series or partner)."""
import json, os, numpy as np
SOC = os.environ.get("SOC", "../society/results")
STEP = os.environ.get("STEP", "../action/step4b")
R4B = os.environ.get("R4B", "results"); W1 = os.environ.get("W1", "results")

def boot(v, n=4000):
    v = np.asarray(v, float); r = np.random.default_rng(0)
    return 2 * float(np.std([v[r.integers(0, len(v), len(v))].mean() for _ in range(n)]))

def unit(succ_lists): return np.array([np.mean(s) for s in succ_lists])

def cell_w1():
    out = {}
    for m, lab in (("linucb", "linucb"), ("conjecture-ucb", "conjecture-ucb"), ("forecast-optimistic", "forecast-optimistic"),
                   ("conjecture-optimistic", "conjecture-optimistic"), ("packets", "selector-order"), ("selector", "selector")):
        res = json.load(open(f"{W1}/w1_{lab}.json"))["res"]
        by = {}
        for x in res: by.setdefault(x["partner"], []).extend(x["succ"])      # the two runs of a partner together
        out[m] = {"u": unit([by[i] for i in sorted(by)]), "ms": float(np.median([t for x in res for t in x["ms"]])),
                  "obs": float(np.median([t for x in res for t in (x["obs_ms"] or [])])) if res[0]["obs_ms"] else None,
                  "choice": [e for x in res for e in (x["choice"] or [])]}
    return out

def saved(x): return [[int(c) for c in s] if isinstance(s, str) else s for s in x["success"]]
def r4b(lab):
    res = json.load(open(f"{R4B}/{lab}_600.json"))["res"]
    return {"u": unit([x["succ"] for x in res]), "ms": float(np.median([t for x in res for t in x["ms"]])),
            "obs": float(np.median([t for x in res for t in x["obs_ms"]])) if res[0].get("obs_ms") else None,
            "choice": [e for x in res for e in (x.get("choice") or [])]}

def cell_chain(world):
    if world == "chain":
        R = json.load(open(f"{STEP}/results_600.json"))["runs"]
        return {"packets": {"u": unit(saved(R["final"])), "ms": None, "obs": None, "choice": []},
                "conjecture-ucb": r4b("ch_ban"), "selector": r4b("ch_sel")}
    if world == "cond":
        C = json.load(open(f"{STEP}/step3c/results_cond_600.json"))["runs"]
        return {"packets": {"u": unit(saved(C["cond_pkm"])), "ms": None, "obs": None, "choice": []},
                "nodes": {"u": unit(saved(C["lnq4"])), "ms": None, "obs": None, "choice": []},
                "conjecture-ucb": r4b("co_ban"), "selector": r4b("co_sel")}
    return {"packets": r4b("fr_ord"), "conjecture-ucb": r4b("fr_ban"), "selector": r4b("fr_sel")}

def cell_soc(sc, goal):
    out = {}
    for m in ("random", "linucb", "conjecture-ucb", "refute", "packets", "selector"):
        f = f"{SOC}/society_{sc}_{m}_{goal}_q4_society_0_0.json"
        if not os.path.exists(f): continue
        res = json.load(open(f))["res"]
        out[m] = {"u": unit([[r["success"] for r in x["runs"]] for x in res]),
                  "ms": float(np.median([t for x in res for r in x["runs"] for t in r["ms"]])),
                  "obs": float(np.median([t for x in res for t in x["obs_ms"]])) if res[0].get("obs_ms") else None,
                  "choice": [e for x in res for e in (x.get("choice") or [])]}
    return out

cells = [("world 1 (25 actions, 4 episodes/partner)", cell_w1()), ("chain world, rules off", cell_chain("free")),
         ("chain world", cell_chain("chain")), ("third world (conditions)", cell_chain("cond"))]
for g in ("prize", "shaped"):
    for sc in ("leva_doppia", "masso_pesante", "masso_leva"):
        cells.append((f"PAI-Society {sc}, goal {g}", cell_soc(sc, g)))
summary = []
for name, c in cells:
    sel = c["selector"]; fixed = {m: v for m, v in c.items() if m != "selector"}
    best = max(fixed, key=lambda m: fixed[m]["u"].mean())
    arms = {m: fixed[m] for m in ("packets", "conjecture-ucb") if m in fixed}
    best_arm = max(arms, key=lambda m: arms[m]["u"].mean())
    d_best = sel["u"] - fixed[best]["u"]; d_arm = sel["u"] - arms[best_arm]["u"]
    share = float(np.mean([e["arm"] == "bandit" for e in sel["choice"]]))
    print(f"\n== {name}")
    for m, v in c.items():
        t = f"  act {v['ms']:.2f} ms" if v["ms"] is not None else ""
        t += f"  learn {v['obs']:.2f} ms" if v.get("obs") is not None else ""
        print(f"  {m:22s} {100*v['u'].mean():5.1f} +- {100*boot(v['u']):4.1f}{t}")
    print(f"  selector - best fixed ({best}) {100*d_best.mean():+.1f} +- {100*boot(d_best):.1f};"
          f"  - best arm ({best_arm}) {100*d_arm.mean():+.1f} +- {100*boot(d_arm):.1f};  bandit share {share:.2f}")
    summary.append({"cell": name, "selector": [100*sel["u"].mean(), 100*boot(sel["u"])], "best": best,
                    "best_value": [100*fixed[best]["u"].mean(), 100*boot(fixed[best]["u"])],
                    "diff_best": [100*d_best.mean(), 100*boot(d_best)], "best_arm": best_arm,
                    "diff_arm": [100*d_arm.mean(), 100*boot(d_arm)], "bandit_share": share,
                    "methods": {m: [100*v["u"].mean(), 100*boot(v["u"]), v["ms"], v.get("obs")] for m, v in c.items()}})
json.dump(summary, open("selector_summary.json", "w"), indent=1)

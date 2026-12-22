"""an_selector_n.py: the selector variants (selector_policy_n) against the fixed methods on every world, paired by
series (chain worlds, PAI-Society) or partner (first world). Writes selector_n_summary.json next to this file.
Folders (environment variables): OLD = saved results of the study (repository), NEW_* = results of the variants."""
import json, os
import numpy as np

REPO = os.environ.get("REPO", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
NEW_W1 = os.environ.get("NEW_W1", os.path.join(REPO, "selector", "results"))
NEW_R4B = os.environ.get("NEW_R4B", os.path.join(REPO, "selector", "results"))
NEW_SOC = os.environ.get("NEW_SOC", os.path.join(REPO, "society", "results"))
OLD_SEL = os.path.join(REPO, "selector", "results")
STEP = os.path.join(REPO, "action", "step4b")
SOC = os.path.join(REPO, "society", "results")
SELECTORS = ("selector", "sel2f", "sel3", "sel4", "sel4f")
ARMS = ("packets", "refute", "nodes", "conjecture-ucb")          # the methods the selectors choose among


def boot(v, n=4000):
    """U (k = 2) of the mean by bootstrap over units."""
    v = np.asarray(v, float); r = np.random.default_rng(0)
    return 2 * float(np.std([v[r.integers(0, len(v), len(v))].mean() for _ in range(n)]))


def unit(succ_lists):
    return np.array([np.mean(s) for s in succ_lists])


def entry(units, res=None, act=None, obs=None):
    """units: success per unit; res: raw results with choice/freeze/obs_ms lists per unit."""
    e = {"u": units, "act": act, "obs_step": None, "obs_unit": None, "choice": [], "freeze": []}
    if res is not None:
        o = [x.get("obs_ms") or [] for x in res]
        if any(o):
            e["obs_step"] = float(np.median([t for l in o for t in l]))      # learning time per transition (median)
            e["obs_unit"] = float(np.mean([sum(l) for l in o]))              # learning time per series/partner (mean)
        e["choice"] = [c for x in res for c in (x.get("choice") or [])]
        e["freeze"] = [x.get("freeze") or [] for x in res]
    return e


# ---------- first world
def w1():
    out = {}
    names = {"linucb": "linucb", "conjecture-ucb": "conjecture-ucb", "forecast-optimistic": "forecast-optimistic",
             "packets": "selector-order", "selector": "selector"}
    for m, lab in names.items():
        out[m] = w1_file(os.path.join(OLD_SEL, f"w1_{lab}.json"))
    for m, lab in (("refute", "nsel-lock-refute"), ("nodes", "nsel-lock-nodes"), ("sel2f", "nsel-sel2f"),
                   ("sel3", "nsel-sel3"), ("sel4", "nsel-sel4"), ("sel4f", "nsel-sel4f")):
        out[m] = w1_file(os.path.join(NEW_W1, f"w1_{lab}.json"))
    return out


def w1_file(path):
    res = json.load(open(path))["res"]
    by, raw = {}, {}
    for x in res:                                                       # the two runs of a partner together
        by.setdefault(x["partner"], []).extend(x["succ"])
        r = raw.setdefault(x["partner"], {"obs_ms": [], "choice": [], "freeze": []})
        r["obs_ms"] += x.get("obs_ms") or []; r["choice"] += x.get("choice") or []; r["freeze"] += x.get("freeze") or []
    keys = sorted(by)
    return entry(unit([by[i] for i in keys]), [raw[i] for i in keys],
                 act=float(np.median([t for x in res for t in x["ms"]])))


# ---------- chain worlds
def saved(x):
    return [[int(c) for c in s] if isinstance(s, str) else s for s in x["success"]]


def r4b(path):
    res = sorted(json.load(open(path))["res"], key=lambda x: x["series"])
    return entry(unit([x["succ"] for x in res]), res, act=float(np.median([t for x in res for t in x["ms"]])))


def chain(world):
    p = {"chain": "ch", "free": "fr", "cond": "co"}[world]
    out = {}
    if world == "chain":
        R = json.load(open(os.path.join(STEP, "results_600.json")))["runs"]
        out["packets"] = entry(unit(saved(R["final"])))
        out["refute"] = entry(unit(saved(R["mix"])))
    elif world == "cond":
        C = json.load(open(os.path.join(STEP, "step3c", "results_cond_600.json")))["runs"]
        out["packets"] = entry(unit(saved(C["cond_pkm"])))
        out["nodes"] = entry(unit(saved(C["lnq4"])))
    else:
        out["packets"] = r4b(os.path.join(OLD_SEL, "fr_ord_600.json"))
    out["conjecture-ucb"] = r4b(os.path.join(OLD_SEL, f"{p}_ban_600.json"))
    out["selector"] = r4b(os.path.join(OLD_SEL, f"{p}_sel_600.json"))
    for v in ("lock-refute", "lock-nodes", "sel2f", "sel3", "sel4", "sel4f"):
        f = os.path.join(NEW_R4B, f"{p}3_{v}_600.json")
        if os.path.exists(f):
            out[v.replace("lock-", "")] = r4b(f)
    return out


# ---------- PAI-Society
def soc(sc, goal):
    out = {}
    for m, folder, lab in [(m, SOC, m) for m in ("random", "linucb", "conjecture-ucb", "refute", "packets", "selector")] + \
            [(m, NEW_SOC, f"nsel-{m}") for m in ("sel2f", "sel3", "sel4", "sel4f")] + [("nodes", NEW_SOC, "nsel-lock-nodes")]:
        f = os.path.join(folder, f"society_{sc}_{lab}_{goal}_q4_society_0_0.json")
        if not os.path.exists(f):
            continue
        res = sorted(json.load(open(f))["res"], key=lambda x: x["series"])
        out[m] = entry(unit([[r["success"] for r in x["runs"]] for x in res]), res,
                       act=float(np.median([t for x in res for r in x["runs"] for t in r["ms"]])))
    return out


cells = [("first world (25 actions, 4 attempts per partner)", w1()), ("chain world, rules off", chain("free")),
         ("chain world", chain("chain")), ("third world (conditions)", chain("cond"))]
for g in ("prize", "shaped"):
    for sc in ("leva_doppia", "masso_pesante", "masso_leva"):
        cells.append((f"PAI-Society {sc}, goal {g}", soc(sc, g)))

summary = []
for name, c in cells:
    fixed = {m: v for m, v in c.items() if m not in SELECTORS}
    arms = {m: v for m, v in fixed.items() if m in ARMS}
    best = max(fixed, key=lambda m: fixed[m]["u"].mean())
    best_arm = max(arms, key=lambda m: arms[m]["u"].mean())
    print(f"\n== {name}")
    rows = {}
    for m, v in c.items():
        t = f"  act {v['act']:.2f} ms" if v["act"] is not None else ""
        if v["obs_step"] is not None:
            t += f"  learn {v['obs_step']:.2f} ms/step, {v['obs_unit']:.0f} ms/unit"
        line = f"  {m:20s} {100*v['u'].mean():5.1f} +- {100*boot(v['u']):4.1f}{t}"
        row = {"value": [100 * v["u"].mean(), 100 * boot(v["u"])], "act_ms": v["act"], "learn_ms_step": v["obs_step"],
               "learn_ms_unit": v["obs_unit"]}
        if m in SELECTORS:
            d_best = v["u"] - fixed[best]["u"]; d_arm = v["u"] - arms[best_arm]["u"]
            share = {a: float(np.mean([e["arm"] == a for e in v["choice"]])) for a in ("order", "refute", "nodes", "bandit")}
            fr = [f for f in v["freeze"] if f]
            line += (f"\n  {'':20s} - best fixed ({best}) {100*d_best.mean():+.1f} +- {100*boot(d_best):.1f};"
                     f" - best arm ({best_arm}) {100*d_arm.mean():+.1f} +- {100*boot(d_arm):.1f};"
                     f" shares " + " ".join(f"{a[0]}{s:.2f}" for a, s in share.items() if s > 0))
            if fr:
                line += f"; switched off in {len(fr)}/{len(v['freeze'])} units: " + \
                        ", ".join(sorted({e['arm'] for f in fr for e in f}))
            row.update({"diff_best": [100 * d_best.mean(), 100 * boot(d_best)], "best": best,
                        "diff_best_arm": [100 * d_arm.mean(), 100 * boot(d_arm)], "best_arm": best_arm,
                        "shares": share, "units_with_switch_off": len(fr), "units": len(v["freeze"])})
        print(line)
        rows[m] = row
    summary.append({"cell": name, "methods": rows})
json.dump(summary, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "selector_n_summary.json"), "w"), indent=1)

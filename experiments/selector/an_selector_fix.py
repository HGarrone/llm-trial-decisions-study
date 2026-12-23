"""an_selector_fix.py: the selector that elects the winner (A, option elect) and never repeats an action that
changed nothing (C, option avoid_noop), against the single methods with and without C, run in the same job.
Two measures per series: success over all attempts, and over the last 30 (after the choice of the method).
python an_selector_fix.py [CHAIN_FIRST SOC_FIRST [cells]]  (final: 800 300; development: 200 100 co,ml)
Chain worlds from R4B ({w}N_{label}_{first}.json), PAI-Society from SOC. Writes selector_fix_summary_<first>.json."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R4B = os.environ.get("R4B", os.path.join(HERE, "results"))
SOC = os.environ.get("SOC", os.path.join(HERE, "..", "society", "results"))
CF, SF = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("800", "300")
ONLY = sys.argv[3].split(",") if len(sys.argv) > 3 else None
METHODS = [("packets", "lock-order"), ("packets + no repeat", "lock-order-n"),
           ("refutation", "lock-refute"), ("refutation + no repeat", "lock-refute-n"),
           ("conjecture-ucb", "lock-bandit"), ("conjecture-ucb + no repeat", "lock-bandit-n"),
           ("nodes-v2", "nodes-v2"), ("nodes, no repeat only", "nodes-noop"),
           ("selector", "sel4v2"), ("selector + elect", "sel4v2e"), ("selector + no repeat", "sel4v2n"),
           ("selector + elect + no repeat", "sel4v2en")]
SELECTORS = [m for m, _ in METHODS if m.startswith("selector")]
LAST = 30


def boot(v, n=4000):
    v = np.asarray(v, float); r = np.random.default_rng(0)
    return 2 * float(np.std([v[r.integers(0, len(v), len(v))].mean() for _ in range(n)]))


def stats(succ, res, act):
    o = [x.get("obs_ms") or [] for x in res]
    return {"all": np.array([np.mean(s) for s in succ]), "last": np.array([np.mean(s[-LAST:]) for s in succ]),
            "act": act, "learn": float(np.median([t for l in o for t in l])) if any(o) else None,
            "choice": [x.get("choice") or [] for x in res], "elect": [x.get("elect") or [] for x in res],
            "noop": [x.get("noop_avoided") or 0 for x in res]}


def load(path):
    return sorted(json.load(open(path))["res"], key=lambda x: x["series"]) if os.path.exists(path) else None


def chain(w):
    out = {}
    for name, lab in METHODS:
        res = load(os.path.join(R4B, f"{w}N_{lab}_{CF}.json"))
        if res:
            out[name] = stats([x["succ"] for x in res], res, float(np.median([t for x in res for t in x["ms"]])))
    return out


def soc(sc, g):
    out = {}
    for name, lab in METHODS:
        res = load(os.path.join(SOC, f"society_{sc}_nsel-{lab}_{g}_q4_society_0_{SF}.json"))
        if res:
            out[name] = stats([[r["success"] for r in x["runs"]] for x in res], res,
                              float(np.median([t for x in res for r in x["runs"] for t in r["ms"]])))
    return out


cells = [("fr", "chain world, rules off", lambda: chain("fr")), ("ch", "chain world", lambda: chain("ch")),
         ("co", "third world (conditions)", lambda: chain("co"))]
for g, gl in (("prize", "P"), ("shaped", "W")):
    for sc, sl in (("leva_doppia", "ld"), ("masso_pesante", "mp"), ("masso_leva", "ml")):
        cells.append((sl + gl, f"PAI-Society {sc}, goal {g}", lambda sc=sc, g=g: soc(sc, g)))

summary = []
for key, cell, f in cells:
    if ONLY and key not in ONLY and key[:2] not in ONLY:
        continue
    c = f()
    if not c:
        continue
    print(f"\n== {cell}   (all attempts | last {LAST})")
    rows = {}
    for m, v in c.items():
        t = f"  act {v['act']:.2f} ms" + (f"  learn {v['learn']:.2f} ms/step" if v["learn"] is not None else "")
        print(f"  {m:30s} {100*v['all'].mean():5.1f} +- {100*boot(v['all']):4.1f} | "
              f"{100*v['last'].mean():5.1f} +- {100*boot(v['last']):4.1f}{t}")
        rows[m] = {"all": [100 * v["all"].mean(), 100 * boot(v["all"])],
                   "last": [100 * v["last"].mean(), 100 * boot(v["last"])], "act_ms": v["act"],
                   "learn_ms_step": v["learn"], "noop_avoided_mean": float(np.mean(v["noop"]))}
    singles = [m for m in c if not m.startswith("selector")]
    dd = {}
    for meas in ("all", "last"):
        if not singles:
            break
        best = max(singles, key=lambda m: c[m][meas].mean())
        for s in [m for m in SELECTORS if m in c]:
            pairs = [(f"{s} - best single ({best})", best)]
            if s != "selector" and "selector" in c:
                pairs.append((f"{s} - selector", "selector"))
            for k, b in pairs:
                d = c[s][meas] - c[b][meas]
                dd[f"{meas}: {k}"] = [100 * d.mean(), 100 * boot(d)]
                print(f"  {meas:4s} {k:62s} {100*d.mean():+5.1f} +- {100*boot(d):4.1f}")
    el = {}
    for s in [m for m in SELECTORS if m in c]:
        ch = [e for series in c[s]["choice"] for e in series]
        share = {a: float(np.mean([e["arm"] == a for e in ch])) for a in ("order", "refute", "nodes", "bandit")}
        ev = [series[0] for series in c[s]["elect"] if series]
        el[s] = {"shares": share, "elected_series": len(ev), "n_series": len(c[s]["elect"]),
                 "elected_arms": {a: sum(e["arm"] == a for e in ev) for a in ("order", "refute", "nodes", "bandit")},
                 "elect_attempt_median": float(np.median([e["attempt"] for e in ev])) if ev else None}
        print(f"  {s:30s} shares " + " ".join(f"{a} {x:.2f}" for a, x in share.items())
              + (f" | elected in {len(ev)}/{len(c[s]['elect'])} series, at attempt ~{el[s]['elect_attempt_median']:.0f}: "
                 + ", ".join(f"{a} {n}" for a, n in el[s]["elected_arms"].items() if n) if ev else ""))
    summary.append({"cell": cell, "methods": rows, "differences": dd, "selectors": el})
json.dump(summary, open(os.path.join(HERE, f"selector_fix_summary_{CF}.json"), "w"), indent=1)

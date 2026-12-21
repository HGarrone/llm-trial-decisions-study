"""Table of the PAI-Society results: success (all attempts, last 30), turns, ms, and paired differences.
python an_society.py [RESULTS_DIR]   (series and attempt seeds are the same for every method: differences are paired)"""
import glob
import json
import os
import sys

import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def load(sc, m, goal, guess):
    p = os.path.join(D, f"society_{sc}_{m}_{goal}_{guess}_0.json")
    if not os.path.exists(p):
        return None
    res = sorted(json.load(open(p))["res"], key=lambda r: r["series"])
    return res


def per_series(res, last=None):
    return np.array([np.mean([x["success"] for x in r["runs"]][-last if last else 0:]) for r in res]) * 100


def boot_u(v, n=2000):
    rng = np.random.default_rng(0)
    return 2 * float(np.std([v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]))


def row(label, res, ref=None):
    a, l30 = per_series(res), per_series(res, 30)
    ms = [t for r in res for x in r["runs"] for t in x["ms"]]
    turns = [x["turns"] for r in res for x in r["runs"] if x["success"]]
    dec = [x["steps"] for r in res for x in r["runs"]]
    s = (f"{label:28s} {a.mean():5.1f} ± {boot_u(a):4.1f}   {l30.mean():5.1f} ± {boot_u(l30):4.1f}   "
         f"turns {np.mean(turns) if turns else 0:5.1f}   decisions {np.mean(dec):4.1f}   "
         f"ms {np.median(ms) if ms else 0:6.3f}")
    if ref is not None:
        d = a - per_series(ref)
        s += f"   diff {d.mean():+5.1f} ± {boot_u(d):4.1f}"
    return s


if __name__ == "__main__":
    for goal in ("prize", "shaped"):
        for sc in ("leva_doppia", "masso_pesante", "masso_leva"):
            print(f"\n== {sc}, goal {goal}   (success %, all 100 attempts and last 30; diff = paired, against packets with Qwen4's guess)")
            ref = load(sc, "packets", goal, "q4_society_0")
            for m, g in (("random", "q4_society_0"), ("linucb", "q4_society_0"), ("conjecture-ucb", "q4_society_0"),
                         ("refute", "flat_guess"), ("refute", "q4_society_0"), ("packets", "flat_guess"),
                         ("packets", "q4_society_0"), ("heuristic", "q4_society_0")):
                res = load(sc, m, goal, g)
                if res is not None:
                    print(row(f"{m} ({'Qwen4' if g.startswith('q4') else 'no guess'})" if m in ("refute", "packets") else m,
                              res, None if (m, g) == ("packets", "q4_society_0") else ref))

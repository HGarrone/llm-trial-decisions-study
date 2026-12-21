"""Piece 1: how well the map finds the true links. python map_eval.py FIRST N OUT"""
import argparse, json, sys, warnings
import numpy as np
import series
from belief_map import BeliefMap, link_probs, mean_effects
from world import load_effects, make_partners
warnings.simplefilter("ignore")
first, n, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
MILD = '{"a2_wrong": -0.25, "a3_wrong": -0.25, "context_wrong": -0.25, "loss_factor": 1.0, "fade_factor": 0.6, "recency": [0.5, 0.6, 0.7, 0.8]}'
args = argparse.Namespace(effects="effects_sense.json", width=20, first=first, series=n, attempts=100, jitter=0.3, order="partner1",
                          seed=0, guess="", effect_prior="results/effects_guess_27b.json", tau=0.0, depth=0, believe=MILD, model="")
eff = load_effects("effects_sense.json"); V = eff["variables"]; partners = make_partners(eff, first + n)
priors = {"c": json.load(open("results/rep_context_8b_0.json", encoding="utf8"))["runs"][0]["answers"]}
true = [(c[i - 1], c[i]) for c in eff["chains"] for i in range(1, len(c))]
orig = series.play_attempt; H = []
def play(pol, cp, *a):
    if not H or H[-1]["pol"] is not pol:
        pol.start_episode(None, None); P = link_probs(pol); ids = cp.ids
        H.append({"pol": pol, "ids": ids, "map": BeliefMap(ids, V), "prior": {f"{x}>{y}": float(P[ids.index(x), ids.index(y)]) for x, y in true}, "log": []})
    h = H[-1]; r = orig(pol, cp, *a)
    h["map"].record(r["actions"], r["success"]); h["map"].update(pol)
    h["log"].append([[h["ids"][x], h["ids"][y]] for x, y in h["map"].edges])
    return r
series.play_attempt = play
res = []
for s in range(first, first + n):
    runs = series.run_series("forecast-plan-tied-c", s, eff, partners, args, {}, priors); h = H[-1]
    res.append({"series": s, "prior": h["prior"], "log": h["log"], "succ": [r["success"] for r in runs], "text": h["map"].text(mean_effects(h["pol"]))}); h["pol"] = None
json.dump(res, open(out, "w"))
T = set(true)
for a in (1, 5, 10, 30, 100):
    f = [len({tuple(e) for e in r["log"][a-1]} & T) for r in res]; w = [len({tuple(e) for e in r["log"][a-1]} - T) for r in res]
    print(f"after {a:3d} attempts: true links shown {np.mean(f):.1f} of 8 (U {2*np.std(f,ddof=1)/len(f)**.5:.1f}), false links shown {np.mean(w):.1f} (U {2*np.std(w,ddof=1)/len(w)**.5:.1f})")
for t in true:
    k = [next((i + 1 for i, l in enumerate(r["log"]) if list(t) in l), None) for r in res]; ok = [x for x in k if x]
    print(f"  {t[0]} > {t[1]}: prior {res[0]['prior'][t[0]+'>'+t[1]]:.3f}, shown at the end in {sum(list(t) in r['log'][-1] for r in res)}/{len(res)}, first shown at attempt (median) {np.median(ok) if ok else None}")
print(res[0]["text"])

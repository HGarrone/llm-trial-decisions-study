"""python an4b.py FIRST base label ...: success first 10 / last 30 / all, paired difference from base, calibration, links."""
import json, sys
import numpy as np
f, labels = sys.argv[1], sys.argv[2:]; rng = np.random.default_rng(0)
R = {l: json.load(open(f"r4b/{l}_{f}.json"))["res"] for l in labels}; A = {l: np.array([x["succ"] for x in R[l]], float) for l in labels}
def b(M):
    v = M.mean(1); I = rng.integers(0, len(v), (4000, len(v))); return f"{100*v.mean():5.1f}+-{200*v[I].mean(1).std(ddof=1):4.1f}"
for l in labels:
    a = A[l]; w = [x for r in R[l] for x in r["watch"]]
    print(f"{l:16s} first10 {b(a[:,:10])} last30 {b(a[:,70:])} all {b(a)} diff {b(a-A[labels[0]])} changed {100*np.mean([x['changed'] for x in w]) if w else 0:4.1f}%"
          f" mistakes {np.mean([r['wrong'] for r in R[l]]):.2f} ms med {np.median(np.concatenate([r['ms'] for r in R[l]])):.1f} mean {np.mean(np.concatenate([r['ms'] for r in R[l]])):.1f}")
    g = np.array([r["series"] % 6 for r in R[l]]); print("    by goal " + " ".join(f"{100*a[g==k].mean():.0f}" for k in range(6)),
          "| links >50%:", {k.split('>')[1]: sum(r["links"][k] > .5 for r in R[l]) for k in R[l][0]["links"]})
eff = json.load(open("effects_chain.json" if "chain" in labels[0] else "effects_sense.json")); true = {tuple(c[:i]) for c in eff["chains"] for i in range(2, len(c) + 1)}
for l in labels:
    if R[l][0].get("n_explore") is not None and any(r["n_explore"] for r in R[l]):
        pk = [{tuple(x) for x in r["packets"]} for r in R[l]]
        print(f"{l:16s} exploration attempts {np.mean([r['n_explore'] for r in R[l]]):.1f} per series; packets right {sum(len(p & true) for p in pk)}, wrong {sum(len(p - true) for p in pk)}; by right packet", {"-".join(t): sum(t in p for p in pk) for t in sorted(true)})
w = np.array([[x["p"] for x in r["watch"]] for r in R[labels[0]]])
if w.size:
    a = A[labels[0]]; print("calibration of the watcher on", labels[0], "Brier", round(float(((w-a)**2).mean()), 3), "constant forecast", round(float(a.var()), 3))
    for lo, hi in ((0,.1),(.1,.3),(.3,.5),(.5,.7),(.7,.9),(.9,1.01)):
        m = (w >= lo) & (w < hi); print(f"   forecast {lo:.1f}-{hi:.1f}: {m.sum():4d} attempts, mean forecast {w[m].mean() if m.any() else 0:.2f}, real success {a[m].mean() if m.any() else 0:.2f}")

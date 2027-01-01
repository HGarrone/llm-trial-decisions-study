"""Paired differences (variant - base) in success %, all attempts and last 30, bootstrap U (k=2) over series;
also the mean time per series (s) of both. Usage: python paired.py"""
import json, numpy as np
SP = "."  # folder holding sel3/r4b and sel3repo; edit to your paths
def r4b(w, v):
    d = json.load(open(f"{SP}/sel3/r4b/{w}N_{v}_200.json"))["res"]
    return {r["series"]: (np.array(r["succ"], float), sum(r["ms"]) / 1e3, r.get("nodes_probes")) for r in d}
def soc(sc, g, v):
    d = json.load(open(f"{SP}/sel3repo/experiments/society/results/society_{sc}_nsel-{v}_{g}_q4_society_0_100.json"))["res"]
    return {r["series"]: (np.array([x["success"] for x in r["runs"]], float), sum(m for x in r["runs"] for m in x["ms"]) / 1e3,
                          r.get("nodes_probes")) for r in d}
def U(x, rng=np.random.default_rng(0)):
    b = rng.choice(x, size=(4000, len(x))).mean(1); return 2 * b.std()
def pair(a, b):
    s = sorted(set(a) & set(b))
    da = np.array([100 * (b[i][0].mean() - a[i][0].mean()) for i in s])
    dl = np.array([100 * (b[i][0][-30:].mean() - a[i][0][-30:].mean()) for i in s])
    ta, tb = np.mean([a[i][1] for i in s]), np.mean([b[i][1] for i in s])
    pr = [b[i][2] for i in s if b[i][2]]
    pstr = f" probes done {np.mean([p[1] for p in pr]):.1f}/{np.mean([p[0] for p in pr]):.1f}" if pr else ""
    return f"n={len(s)}  all {da.mean():+.1f} +/- {U(da):.1f}  last30 {dl.mean():+.1f} +/- {U(dl):.1f}  time/series {ta:.1f} -> {tb:.1f} s{pstr}"
for w, name in [("co", "third world"), ("ch", "chain world")]:
    for base, var in [("nodes-v2", "nodes-v2w"), ("sel4v2en", "sel4v2enw")]:
        try: print(f"{name:22s} {var:10s}", pair(r4b(w, base), r4b(w, var)))
        except FileNotFoundError as e: print(name, var, "missing")
for sc, g in [("masso_leva", "prize"), ("masso_leva", "shaped"), ("masso_pesante", "prize")]:
    for base, var in [("nodes-v2", "nodes-v2w"), ("sel4v2en", "sel4v2enw")]:
        try: print(f"{sc+' '+g:22s} {var:10s}", pair(soc(sc, g, base), soc(sc, g, var)))
        except FileNotFoundError: print(sc, g, var, "missing")

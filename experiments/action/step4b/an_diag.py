"""Analysis of the diagnosis replays: python an_diag.py FIRST"""
import json, sys
from collections import Counter
import numpy as np
f = sys.argv[1]
T = json.load(open(f"tied_{f}.json")); O6 = json.load(open(f"oracle6_{f}.json")); O3 = json.load(open(f"oracle3_{f}.json"))
rng = np.random.default_rng(0)
def boot(M):                                   # M: series x attempts (0/1), mean and U (k=2) by series bootstrap
    M = np.asarray(M, float); n = len(M)
    b = [M[rng.integers(0, n, n)].mean() for _ in range(2000)]
    return f"{100*M.mean():.1f} ± {200*np.std(b, ddof=1):.1f}"
succ = lambda R: np.array([[r["success"] for r in x["runs"]] for x in R])
t, o6, o3 = succ(T), succ(O6), succ(O3)
print(f"== series {f}-{int(f)+23}: success over all 100 attempts")
print("  current method", boot(t), " | true rules, 3 ahead", boot(o3), " | true rules, 6 ahead", boot(o6))
print("  paired current - oracle3:", boot(t - o3), " oracle3 - oracle6:", boot(o3 - o6))
print("  last 30: current", boot(t[:, 70:]), " oracle6", boot(o6[:, 70:]), " first 10: current", boot(t[:, :10]))
fail = (t == 0)
print(f"  failures of current: {fail.sum()} of {t.size}; of these the 6-ahead oracle also fails in {(fail & (o6 == 0)).sum()},"
      f" the 3-ahead oracle fails in {(fail & (o3 == 0)).sum()}")
# end reasons
ends = Counter(r["end"] for x in T for r in x["runs"] if not r["success"]); print("  how failed attempts end:", dict(ends))
# per-step kinds in failed vs successful attempts
def kinds(sel):
    c = Counter(); n = 0
    for x in T:
        for a, r in enumerate(x["runs"]):
            if not sel(a, r): continue
            for st in r["steps_log"]:
                n += 1
                c["A2 out of order (wasted)"] += st["chain"] == "A2wrong"
                c["A3 out of order (harm)"] += st["chain"] == "A3wrong"
                c["repeated at once (annoys)"] += st["rec"] == 0
                c["repeated within 4 (weaker)"] += st["rec"] > 0
                c["faded (condition true)"] += st["fade"]
                c["mistake (moves away)"] += st["wrong"]
                c["differs from 6-ahead oracle"] += st["k"] != st["o6"]
                c["differs from 3-ahead oracle"] += st["k"] != st["o3"]
                c["A1 prepare"] += st["chain"] == "A1"
                c["A2/A3 in order"] += st["chain"] in ("A2ok", "A3ok")
    return n, c
for lab, sel in (("failed, last 30", lambda a, r: not r["success"] and a >= 70), ("failed, all", lambda a, r: not r["success"]),
                 ("successful, all", lambda a, r: r["success"])):
    n, c = kinds(sel); print(f"  steps in {lab} attempts: {n}; " + "; ".join(f"{k} {100*v/n:.1f}%" for k, v in c.items()))
# per goal
goals = Counter(); gs = Counter()
for x in T:
    goals[x["goal"]] += 100; gs[x["goal"]] += sum(r["success"] for r in x["runs"])
o6g = Counter()
for x in O6: o6g[x["goal"]] += sum(r["success"] for r in x["runs"])
print("  by goal (current / oracle6, %):", {g: f"{100*gs[g]/goals[g]:.0f}/{100*o6g[g]/goals[g]:.0f}" for g in sorted(goals)})
# beliefs at the end vs truth
eff = json.load(open("E:/AI/PAI_1shot_forecast/experiments/action/effects_sense.json"))
found = Counter(); false_links = []; conf = []
for x in T:
    ids = x["ids"]; fl = 0
    for j, (tp, lev) in x["truth"].items():
        b = x["beliefs"][j]
        if tp >= 0:
            ok = b[0] == tp
            found[ids[int(j)]] += ok
        elif b[0] >= 0:
            fl += 1
    false_links.append(fl)
print("  true links believed at the end (of 24 series):", dict(found))
print("  false links believed at the end, per series: mean", np.mean(false_links), "max", max(false_links))
# first divergence from oracle6 in failed attempts: kind of the chosen action and was its rule believed right
first = Counter()
for x in T:
    for r in x["runs"]:
        if r["success"]: continue
        for st in r["steps_log"]:
            if st["k"] != st["o6"]:
                first[(st["chain"], "rep" if st["rec"] >= 0 else "", "mistake" if st["wrong"] else "")] += 1; break
print("  first step that differs from the 6-ahead oracle, failed attempts:", first.most_common(10))

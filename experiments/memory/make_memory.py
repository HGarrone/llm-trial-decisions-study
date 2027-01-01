"""Memory of similar cases, one file per goal, from the training series: python make_memory.py TRAIN.json OUTPREFIX
effects: learned effect of every action (most played arm other than the bandit; mean over the series of that goal);
packets: union of the packets found; cases: wins and plays of every arm, summed and divided by the number of series
(the memory weighs as much as one series)."""
import json, sys, numpy as np
src, out = sys.argv[1], sys.argv[2]
eff = json.load(open("effects_cond.json")); NG = len(eff["goals"])
res = json.load(open(src))["res"]
for g in range(NG):
    rs = [r for r in res if r["series"] % NG == g]
    if not rs: continue
    effs, packs, cases = [], set(), {}
    for r in rs:
        plays = {}
        for c in r["choice"]:
            if c["success"] is None: continue                     # the last attempt is settled only at the next start
            plays[c["arm"]] = plays.get(c["arm"], 0) + 1
            w, p = cases.get(c["arm"], (0.0, 0.0)); cases[c["arm"]] = (w + (c["success"] or 0), p + 1)
        struct = [a for a in sorted(plays, key=lambda a: -plays[a]) if a != "bandit" and a in r["effects"]]
        arm = struct[0] if struct else "order"
        effs.append(r["effects"][arm])
        packs |= {tuple(p) for p in r["packets"]}
    names = effs[0].keys()
    mem = {"effects": {n: list(np.mean([e[n] for e in effs], axis=0)) for n in names},
           "packets": [list(p) for p in sorted(packs)],
           "cases": {a: [w / len(rs), p / len(rs)] for a, (w, p) in cases.items()},
           "series": [r["series"] for r in rs]}
    json.dump(mem, open(f"{out}{g}.json", "w"), indent=1)
    print("goal", g, "series", mem["series"], "packets", len(mem["packets"]), "cases", {a: [round(x, 1) for x in v] for a, v in mem["cases"].items()})

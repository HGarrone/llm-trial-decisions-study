"""Per-arm knowledge at the end of a selector series (third world): probability mass each arm's belief puts on the
true preparations of each action (P[a, b] = b works only right after a). Usage (from the flat run folder of the step4b files): python an_arm_knowledge.py FIRST N 'label=spec'"""
import sys, json, numpy as np
from concurrent.futures import ProcessPoolExecutor
def job(s):
    import belief_map, run4b
    eff = json.load(open("effects_cond.json"))
    store = {}
    orig = belief_map.link_probs
    def wrapped(p):
        if hasattr(p, "arms"):
            ids = list(p.ids) if hasattr(p, "ids") else None
            for name, arm in p.arms.items():
                if getattr(arm, "belief", None) is not None and hasattr(arm, "li"):
                    store[name] = (orig(arm), list(arm.ids))
        return orig(p)
    belief_map.link_probs = wrapped
    spec = sys.argv[3]
    label, sp = spec.split("=", 1)
    r = run4b.one((label, sp, s))
    out = {}
    for name, (P, ids) in store.items():
        true_mass, false_mass, free_mass = [], [], []
        for b in ids:
            j = ids.index(b)
            conds = eff["requires"].get(b, [])
            preps = {a for c in conds for a in eff["conditions"][c]["from"]}
            col = P[:, j]
            if preps:
                t = sum(col[ids.index(a)] for a in preps if a in ids)
                true_mass.append(t); false_mass.append(col.sum() - t)
            else:
                free_mass.append(col.sum())
        out[name] = (float(np.mean(true_mass)), float(np.mean(false_mass)), float(np.mean(free_mass)))
    el = r["elect"][0]["arm"] if r["elect"] else "-"
    return s, out, el, sum(r["succ"])
if __name__ == "__main__":
    first, n = int(sys.argv[1]), int(sys.argv[2])
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(job, range(first, first + n)))
    arms = sorted({a for _, o, _, _ in res for a in o})
    print("arm: mean prob on true preps (actions with a need) / on wrong preps / on any prep (actions with no need)")
    for a in arms:
        v = np.array([o[a] for _, o, _, _ in res if a in o])
        print(f"{a:8s} {v[:,0].mean():.2f} / {v[:,1].mean():.2f} / {v[:,2].mean():.2f}")
    for s, o, el, su in res:
        best = max(o, key=lambda a: o[a][0] - o[a][1])
        print(s, "elected", el, "best-knowing", best, "succ", su, {a: round(o[a][0], 2) for a in arms})

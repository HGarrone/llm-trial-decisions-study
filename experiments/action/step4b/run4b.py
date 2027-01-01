"""Step 4b runner. python run4b.py FIRST N WORKERS label=ClassModule.Class:{json kwargs} ...  -> r4b/<label>_<FIRST>.json"""
import os
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import argparse, importlib, json, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
MILD = '{"a2_wrong": -0.25, "a3_wrong": -0.25, "context_wrong": -0.25, "loss_factor": 1.0, "fade_factor": 0.6, "recency": [0.5, 0.6, 0.7, 0.8]}'
def one(job):
    label, spec, s = job
    import numpy as np, series
    from belief_map import link_probs
    from world import load_effects, make_partners
    warnings.simplefilter("ignore")
    path, kw = spec.split(":", 1); mod, cls = path.split("."); C = getattr(importlib.import_module(mod), cls); kw = json.loads(kw); af = kw.pop("_answers", "rep_context_8b_0"); bel = kw.pop("_believe", MILD); ep = kw.pop("_effects", "results/effects_guess_27b.json")
    args = argparse.Namespace(width=20, attempts=int(os.environ.get("ATTEMPTS", 100)), jitter=0.3, order="partner1", seed=0, effect_prior=ep,
                              tau=0.0, depth=0, believe=bel)
    world = kw.pop("_world", "effects_sense.json"); pr = kw.pop("_pairs", None)
    rl = kw.pop("_rules", None)                                   # rules of the chain world switched on (default: all)
    import antibandit                                             # a worker process runs many jobs: reset what a job may change
    series.RULES = antibandit.RULES if rl is None else tuple(rl)
    series.ChainPartner = antibandit.ChainPartner
    if pr: kw["pair_prior"] = json.load(open(f"results/{pr}.json"))["pairs"]
    cd = kw.pop("_conds", None)                                  # the LLM's first guess of the conditions (node_policy)
    if cd: (kw.setdefault("node_kwargs", {}) if "arms" in kw else kw)["conditions"] = json.load(open(f"results/{cd}.json"))  # selector: to its nodes arm
    cp = kw.pop("_causes", None)                                  # DecideKV's ordered causes of every action -> priority 1, 1/2, 1/3 ...
    if cp: kw["pair_prior"] = {f"{a}>{b}": 1 / (i + 1) for b, l in json.load(open(f"results/{cp}.json"))["causes"][str(s)].items() for i, a in enumerate(l)}
    tb = kw.pop("_table", None)
    if tb: kw["table"] = json.load(open(f"results/{tb}.json"))["causes"][str(s)]
    eff = load_effects(world); partners = make_partners(eff, s + 1)
    mp = kw.pop("_memory", None); parts = kw.pop("_mem_parts", [])  # memory of similar cases (same goal), made by make_memory.py
    if mp:
        mp = mp.replace("{g}", str(s % len(eff["goals"]))); mem = json.load(open(mp))
        if "effects" in parts: args.effect_prior = mp                 # learned effects instead of the LLM's guess
        if "packets" in parts: kw["packet_memory"] = mem["packets"]
        if "cases" in parts: kw["case_prior"] = mem["cases"]
    ans = json.load(open(f"results/{af}.json", encoding="utf8"))["runs"][0]["answers"]
    keep = {}
    if "conditions" in eff:                                       # third world: conditions between the actions
        from condition_world import ConditionPartner
        series.ChainPartner = ConditionPartner
    if cls == "OraclePlanPolicy":                                  # reference: the planner that knows the true rules
        from chain_policies import OraclePlanPolicy
        series.build = lambda names, seed, K, V, texts, *a, **k: {names[0]: OraclePlanPolicy(V, depth=kw.get("depth", 3), width=20)}
        runs = series.run_series(label, s, eff, partners, args, {})
        return {"series": s, "ids": [], "links": {}, "succ": [r["success"] for r in runs], "wrong": [r["wrong"] for r in runs],
                "actions": [r["actions"] for r in runs], "ms": [m for r in runs for m in r["ms"]], "watch": []}
    def build(names, seed, K, V, texts, idx, a, b, info, **k):
        keep["p"] = C(names[0], V, k["ids"], texts, info.rules, answers=ans, seed=1000 * seed + 8, **kw); keep["ids"] = k["ids"]
        return {names[0]: keep["p"]}
    series.build = build
    runs = series.run_series(label, s, eff, partners, args, {})
    p, ids = keep["p"], keep["ids"]; P = link_probs(p)
    links = {f"{c[i-1]}>{c[i]}": float(P[ids.index(c[i-1]), ids.index(c[i])]) for c in eff["chains"] for i in range(1, len(c))}
    return {"series": s, "ids": ids, "links": links, "succ": [r["success"] for r in runs], "wrong": [r["wrong"] for r in runs],
            "actions": [r["actions"] for r in runs], "ms": [m for r in runs for m in r["ms"]],
            "explore": getattr(p, "explore_log", None), "n_explore": getattr(p, "n_explore", 0), "packets": [[ids[a] for a in x] for x in sorted(getattr(p, "packets", []))], "need": getattr(p, "need_log", None),
            "watch": [{k: v for k, v in l.items() if k != "path"} for l in getattr(p, "watch_log", [])],
            "choice": getattr(p, "choice_log", None), "obs_ms": getattr(p, "observe_ms", None),
            "freeze": getattr(p, "freeze_log", None), "elect": getattr(p, "elect_log", None),
            "noop_avoided": getattr(p, "noop_avoided", None),
            "effects": {a: {ids[j]: [float(v) for v in row] for j, row in enumerate(q.belief.effect_means())} for a, q in getattr(p, "arms", {}).items() if getattr(q, "belief", None) is not None}}
def main():
    first, n, w = map(int, sys.argv[1:4]); os.makedirs("r4b", exist_ok=True)
    specs = [a.split("=", 1) for a in sys.argv[4:]]
    jobs = [(l, sp, s) for l, sp in specs for s in range(first, first + n)]; t0 = time.time(); got = {}
    with ProcessPoolExecutor(w) as ex:
        for job, r in zip(jobs, ex.map(one, jobs)):
            got.setdefault(job[0], []).append(r)
            if len(got[job[0]]) == n:
                json.dump({"spec": job[1], "res": got[job[0]]}, open(f"r4b/{job[0]}_{first}.json", "w"))
                print(job[0], round(100 * sum(sum(x["succ"]) for x in got[job[0]]) / n / 100, 1), f"{time.time()-t0:.0f} s", flush=True)
if __name__ == "__main__": main()

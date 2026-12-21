"""Diagnosis of the failures of forecast-plan-tied (step 4b, piece 0). Replays the series with per-step logging.
Usage: python diag.py ACTION_DIR first n_series policy out.json [depth]"""
import argparse, json, os, sys, time, warnings
import numpy as np
AD = sys.argv[1]; sys.path.insert(0, AD)
import series, policies
from antibandit import plan_action, holds
from world import goal_distance, load_effects, make_partners

first, n, name, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
depth = int(sys.argv[6]) if len(sys.argv) > 6 else 0
MILD = '{"a2_wrong": -0.25, "a3_wrong": -0.25, "context_wrong": -0.25, "loss_factor": 1.0, "fade_factor": 0.6, "recency": [0.5, 0.6, 0.7, 0.8]}'
args = argparse.Namespace(effects="effects_sense.json", width=20, first=first, series=n, attempts=100, jitter=0.3,
                          order="partner1", seed=0, guess="", effect_prior=os.path.join(AD, "results/effects_guess_27b.json"),
                          tau=0.0, depth=depth, believe=MILD, model="qwen3:8b")
eff = load_effects(os.path.join(AD, args.effects))
V = eff["variables"]
partners = make_partners(eff, first + n)
with open(os.path.join(AD, "results/rep_context_8b_0.json"), encoding="utf8") as fh:
    priors = {"context8b_0": json.load(fh)["runs"][0]["answers"]}

LOG = {"pol": None}

def true_kind(cp, s, j, mem):
    """How the world treats shown action j now: chain status, fade, recency position."""
    k = cp.perm[j]
    prev = mem[0]; prev_true = cp.perm[prev] if prev >= 0 else None
    chain = "none"
    if k in cp.position:
        c, p = cp.position[k]
        if p == 1: chain = "A1"
        elif p == 2: chain = "A2ok" if (cp.position.get(prev_true) == (c, 1) and mem[2]) else "A2wrong"
        else: chain = "A3ok" if (cp.position.get(prev_true) == (c, 2) and mem[2]) else "A3wrong"
    fade = bool(k in cp.fades and holds(s, cp.fades[k]))
    rec = mem[1].index(j) if j in mem[1] else -1
    return chain, fade, rec

def play(policy, partner, s0, goal, z, V_):
    partner.reset(); policies.RECENT.clear(); policy.start_episode(s0, goal)
    margin = partner.error_margin + 1e-9
    s = np.asarray(s0, float)
    rec = {"d0": goal_distance(s, goal, V), "wrong": 0, "actions": [], "ms": [], "steps_log": []}
    for t in range(len(z)):
        d = goal_distance(s, goal, V)
        if d == 0: break
        mem = partner.memory
        ora6 = plan_action(partner, s, mem, goal, V, 6, 20)
        ora3 = plan_action(partner, s, mem, goal, V, 3, 20)
        t0 = time.perf_counter(); k = policy.act(s, goal); ms = 1000 * (time.perf_counter() - t0)
        kind = true_kind(partner, s, k, mem)
        exp_true = partner.transition(s, k, mem)[0]
        # what the policy's MAP model predicted for its action
        try:
            h = policy.belief.map_index(k)
            rule = policy.rules_of(k, h)
            pred_map = (rule[0], int(rule[1]), rule[2], rule[3])
        except Exception:
            pred_map = None
        s2 = partner.step(s, k, z[t])
        policy.observe(s, k, s2, goal)
        policies.RECENT.insert(0, partner.texts[k])
        d2 = goal_distance(s2, goal, V)
        wrong = d2 > d + margin
        rec["steps_log"].append({"s": s.round(3).tolist(), "k": int(k), "o6": int(ora6), "o3": int(ora3), "d": d, "d2": d2,
                                 "dexp": goal_distance(exp_true, goal, V), "wrong": bool(wrong), "chain": kind[0],
                                 "fade": kind[1], "rec": kind[2], "map": [pred_map[0], pred_map[1], pred_map[2] is not None] if pred_map else None})
        rec["actions"].append(int(k)); rec["ms"].append(ms)
        s = s2
        if wrong:
            rec["wrong"] += 1
            if rec["wrong"] >= partner.max_errors: break
    rec["d_final"] = goal_distance(s, goal, V); rec["success"] = int(rec["d_final"] == 0); rec["steps"] = len(rec["actions"])
    rec["end"] = "success" if rec["success"] else ("errors" if rec["wrong"] >= partner.max_errors else "steps")
    LOG["pol"] = policy; LOG["cp"] = partner
    return rec

series.play_attempt = play
warnings.simplefilter("ignore")
res = []
for s in range(first, first + n):
    runs = series.run_series(name, s, eff, partners, args, {}, priors)
    pol, cp = LOG["pol"], LOG["cp"]
    # final beliefs vs truth: for every shown action, MAP predecessor/level and true predecessor/level
    truth, beliefs = {}, {}
    for j in range(len(cp.perm)):
        k = cp.perm[j]
        if k in cp.position:
            c, p = cp.position[k]
            tp = cp.perm.index(cp.partner.ids.index(eff["chains"][c][p - 2])) if p > 1 else -1
            truth[j] = [tp, p]
        else:
            truth[j] = [-1, 1]
        if hasattr(pol, "belief") and pol.belief is not None:
            r = pol.rules_of(j, pol.belief.map_index(j))
            post = pol.belief.posterior(j)
            beliefs[j] = [int(r[0]), int(r[1]), r[2] is not None, r[3] is not None, float(post.max())]
    res.append({"series": s, "ids": cp.ids, "goal": series.series_setup(eff, s)[0], "runs": runs, "truth": truth, "beliefs": beliefs})
    print(s, "success", np.mean([r["success"] for r in runs]).round(3), flush=True)
json.dump(res, open(out, "w"))

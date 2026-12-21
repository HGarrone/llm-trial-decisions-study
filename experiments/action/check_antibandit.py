"""Checks of the chain world without any learning agent: per configuration of rules, the share of episodes that one
repeated action can solve, and the success of a greedy (one step ahead) and of a beam-search planner that know the true
rules. With "costly" on, an episode is lost after max_errors actions that move the partner away from the goal.

    python check_antibandit.py [--partners 120] [--depth 6] [--width 10]
"""
import argparse
import json
import os
import time
from statistics import median

from antibandit import RULES, ChainPartner, plan_action
from world import EPISODES, episode_setup, goal_distance, load_effects, make_partners


def play(ab, s0, goal, V, z, choose):
    """One episode from s0 with the noise rows z; choose(s) gives the action. Returns (success, list of ms per call)."""
    ab.reset()
    s, errors, ms = s0.copy(), 0, []
    for t in range(len(z)):
        d = goal_distance(s, goal, V)
        t0 = time.perf_counter()
        j = choose(s)
        ms.append(1000 * (time.perf_counter() - t0))
        s = ab.step(s, j, z[t])
        d2 = goal_distance(s, goal, V)
        if d2 == 0:
            return True, ms
        if d2 > d + ab.error_margin:
            errors += 1
            if ab.max_errors is not None and errors >= ab.max_errors:
                return False, ms
    return False, ms


def main():
    """Run every configuration and save the results."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--partners", type=int, default=120)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--width", type=int, default=10)
    parser.add_argument("--effects", default="effects_chain.json")
    parser.add_argument("--out", default="results/chain_checks.json")
    args = parser.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    eff = load_effects(os.path.join(here, args.effects))
    V = eff["variables"]
    goals = eff["goals"]
    partners = make_partners(eff, args.partners)
    K = len(eff["actions"])
    results = {}
    for config in ["none", *RULES, "all"]:
        rules = list(RULES) if config == "all" else ([] if config == "none" else [config])
        n = {"repeat": 0, "greedy": 0, "plan": 0}
        per_goal = {g: {"episodes": 0, "repeat": 0, "greedy": 0, "plan": 0} for g in range(len(goals))}
        plan_ms, excluded, total = [], 0, 0
        for i in range(args.partners):
            ab = ChainPartner(partners[i], list(range(K)), eff, rules)
            for e in range(EPISODES):
                s0, g, z = episode_setup(eff, i, e)
                goal = goals[g]
                if goal_distance(s0, goal, V) == 0:
                    excluded += 1
                    continue
                total += 1
                per_goal[g]["episodes"] += 1
                ok = {"repeat": any(play(ab, s0, goal, V, z, lambda s, j=j: j)[0] for j in range(K))}
                ok["greedy"] = play(ab, s0, goal, V, z, lambda s: min(
                    range(K), key=lambda j: (goal_distance(ab.expected(s, j), goal, V), j)))[0]
                ok["plan"], ms = play(ab, s0, goal, V, z, lambda s: plan_action(
                    ab, s, ab.memory, goal, V, args.depth, args.width))
                plan_ms.extend(ms)
                for key, v in ok.items():
                    n[key] += int(v)
                    per_goal[g][key] += int(v)
        res = {key: v / total for key, v in n.items()}
        res.update({"plan_ms_median": median(plan_ms), "episodes": total, "excluded": excluded,
                    "per_goal": {g: {key: (v[key] / v["episodes"] if v["episodes"] else None)
                                     for key in ("repeat", "greedy", "plan")} | {"episodes": v["episodes"]}
                                 for g, v in per_goal.items()}})
        results[config] = res
        print(f"{config}: repeat {res['repeat']:.3f}  greedy {res['greedy']:.3f}  plan {res['plan']:.3f}  "
              f"plan {res['plan_ms_median']:.1f} ms/call  ({total} episodes, {excluded} excluded)", flush=True)
    with open(out, "w", encoding="utf8") as f:
        json.dump({"args": vars(args), "results": results}, f, indent=1)


if __name__ == "__main__":
    main()

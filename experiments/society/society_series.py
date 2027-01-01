"""society_series.py: learning methods on PAI-Society, series of attempts.
python society_series.py SCENARIO FIRST N WORKERS GUESS method ...  ->  results/society_<SCENARIO>_<method>_<FIRST>.json"""
import os
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "action"
for p in (str(HERE), str(STUDY), str(STUDY / "step4b"), str(STUDY / "step4b" / "step3c"), str(HERE.parent / "selector")):
    if p not in sys.path:
        sys.path.insert(0, p)
from policies import RandomPolicy, LinUCBPolicy, ConjectureUCBPolicy, N_FEAT   # from STUDY (do not look for them)
from tied_refute import TiedRefutePolicy                                     # from STUDY
from packet_policy import PacketPolicy                                       # from STUDY/step4b
from society_adapter import SOCIETY_HOME
from society.world import load_roster
from society_adapter import VARIABLES, MACROS, GOAL, SocietyEnv, scenarios, heuristic_episode
GOAL_MODE = os.environ.get("GOAL_MODE", "prize")      # prize: only "prize taken"; shaped: also "distance to the prize" 0
if GOAL_MODE == "shaped":
    GOAL = {"conds": [["prize taken", ">=", 5.0], ["distance to the prize", "<=", 0.0]]}
RULES = {"a2_wrong": -0.25, "a3_wrong": -0.25, "context_wrong": -0.25, "loss_factor": 1.0, "fade_factor": 0.6,
         "recency": [1.0, 1.0, 1.0, 1.0]}
METHODS = ("random", "linucb", "conjecture-ucb", "refute", "packets", "heuristic")


def make_policy(method, s, ids, texts, guess):
    seed = 1000 * s + 8
    if method == "random":
        p = RandomPolicy(8, seed)
    elif method == "linucb":
        p = LinUCBPolicy(8, VARIABLES)
    elif method == "conjecture-ucb":
        M0 = np.zeros((8 * N_FEAT, 5))
        for k in range(8):
            M0[k * N_FEAT] = guess["effects"][ids[k]]
        p = ConjectureUCBPolicy(8, VARIABLES, lambda st: (M0, 0.0))
    elif method == "refute":
        p = TiedRefutePolicy("refute", VARIABLES, ids, texts, RULES, answers=guess["answers"], width=20,
                             seed=seed)
        p.mean_effect = np.array([guess["effects"][i] for i in ids], dtype=float)
        p.sd[6] = 1.0
        p.tau = p.chance = 0.0
    elif method == "packets":
        p = PacketPolicy("packets", VARIABLES, ids, texts, RULES, answers=guess["answers"], width=20,
                         seed=seed, z_link=2.5)
        p.mean_effect = np.array([guess["effects"][i] for i in ids], dtype=float)
        p.sd[6] = 1.0
        p.tau = p.chance = 0.0
    elif method.startswith("selector"):                  # selector, selector-order, selector-bandit (the modes)
        from selector_policy import SelectorPolicy        # from ../selector
        mode = method.split("-", 1)[1] if "-" in method else "select"
        p = SelectorPolicy("selector", VARIABLES, ids, texts, RULES, answers=guess["answers"], width=20,
                           seed=seed, mode=mode, z_link=2.5)
        p.mean_effect = np.array([guess["effects"][i] for i in ids], dtype=float)
        p.sd[6] = 1.0
        p.tau = p.chance = 0.0
    elif method.startswith("nsel-"):                     # selector_policy_n variants (../selector/selector_variants.py)
        from selector_policy_n import SelectorPolicy as SelectorN
        from selector_variants import VARIANTS
        v = dict(VARIANTS[method[len("nsel-"):]])
        node_extra = v.pop("node_extra", {})
        if "nodes" in v["arms"]:                            # Qwen4's first guess of the conditions (raise_double off,
            with open(HERE / "results" / "qc_society.json", encoding="utf8") as fh:   # as on the third world)
                v["node_kwargs"] = {"conditions": json.load(fh), "raise_double": False, **node_extra}
        p = SelectorN("selector", VARIABLES, ids, texts, RULES, answers=guess["answers"], width=20,
                      seed=seed, z_link=2.5, **v)
        p.mean_effect = np.array([guess["effects"][i] for i in ids], dtype=float)
        p.set_sd(6, 1.0)
        p.tau = p.chance = 0.0
    elif method == "heuristic":
        return None
    else:
        raise ValueError(f"unknown method {method!r}")
    p.new_partner()
    return p


def play(env, pol, perm, seed, max_decisions=16):
    s = env.reset(seed)
    pol.start_episode(s, GOAL)
    actions, ms = [], []
    n_decisions = 0
    while not env.done() and n_decisions < max_decisions:
        t0 = time.perf_counter()
        k = pol.act(s, GOAL)
        ms.append((time.perf_counter() - t0) * 1000.0)
        s2 = env.step(int(perm[k]))
        pol.observe(s, k, s2, GOAL)
        actions.append(int(perm[k]))
        s = s2
        n_decisions += 1
    return {"success": int(env.success()), "turns": env.w.tick, "steps": n_decisions,
            "actions": actions, "ms": ms, "wrong": 0}


def run_series(job):
    warnings.simplefilter("ignore")
    scenario_name, method, s, guess, attempts = job
    roster = load_roster(SOCIETY_HOME)
    scenario = scenarios()[scenario_name]
    perm = np.random.default_rng(s).permutation(8)
    ids = [MACROS[m][0] for m in perm]
    texts = [MACROS[m][1] for m in perm]
    runs = []
    if method == "heuristic":
        for a in range(attempts):
            seed = 1000 * s + a
            ok, turns = heuristic_episode(scenario, roster, seed)
            runs.append({"success": int(ok), "turns": turns, "steps": 0, "actions": [], "ms": [], "wrong": 0})
        return {"series": s, "runs": runs}
    env = SocietyEnv(scenario, roster)
    pol = make_policy(method, s, ids, texts, guess)
    for a in range(attempts):
        seed = 1000 * s + a
        runs.append(play(env, pol, perm, seed))
    return {"series": s, "runs": runs, "choice": getattr(pol, "choice_log", None), "obs_ms": getattr(pol, "observe_ms", None),
            "freeze": getattr(pol, "freeze_log", None), "elect": getattr(pol, "elect_log", None),
            "noop_avoided": getattr(pol, "noop_avoided", None),
            "nodes_need": getattr(getattr(pol, "arms", {}).get("nodes"), "need_log", None),
            "nodes_dur": getattr(getattr(pol, "arms", {}).get("nodes"), "dur_log", None),
            "nodes_probes": [len(getattr(getattr(pol, "arms", {}).get("nodes"), "probe_log", [])),
                             getattr(getattr(pol, "arms", {}).get("nodes"), "probe_done", 0)]}


def summary(res):
    def boot_std(values):
        values = np.asarray(values, dtype=float)
        rng = np.random.default_rng(0)
        means = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(2000)]
        return 2.0 * float(np.std(means))

    per_series = []
    for r in res:
        succ = np.array([x["success"] for x in r["runs"]], dtype=float)
        per_series.append((succ.mean(), succ[-30:].mean()))
    all_vals = [v for v, _ in per_series]
    last_vals = [v for _, v in per_series]
    all_mean = 100.0 * float(np.mean(all_vals)) if all_vals else 0.0
    last_mean = 100.0 * float(np.mean(last_vals)) if last_vals else 0.0
    all_u = 100.0 * boot_std(all_vals) if all_vals else 0.0
    last_u = 100.0 * boot_std(last_vals) if last_vals else 0.0

    turns_list, ms_list = [], []
    for r in res:
        for x in r["runs"]:
            if x["success"]:
                turns_list.append(x["turns"])
            ms_list.extend(x["ms"])
    turns = float(np.mean(turns_list)) if turns_list else 0.0
    ms = float(np.median(ms_list)) if ms_list else 0.0
    return {"all": [all_mean, all_u], "last30": [last_mean, last_u],
            "turns": turns, "ms": ms, "n_series": len(res)}


def main():
    SCENARIO, FIRST, N, WORKERS, GUESS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    methods = sys.argv[6:]
    guess = json.load(open(GUESS))
    attempts = int(os.environ.get("ATTEMPTS", "100"))
    jobs = [(SCENARIO, m, s, guess, attempts) for m in methods for s in range(FIRST, FIRST + N)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(WORKERS) as ex:
        results = list(ex.map(run_series, jobs))
    out = Path(HERE) / "results"
    out.mkdir(exist_ok=True)
    for m in methods:
        res = [r for job, r in zip(jobs, results) if job[1] == m]
        summ = summary(res)
        (out / f"society_{SCENARIO}_{m}_{GOAL_MODE}_{Path(GUESS).stem}_{FIRST}.json").write_text(json.dumps(
            {"scenario": SCENARIO, "method": m, "guess": GUESS, "goal": GOAL, "summary": summ, "res": res}))
        print(f"{m}: all {summ['all'][0]:.1f} +/- {summ['all'][1]:.1f}  last30 {summ['last30'][0]:.1f} "
              f"+/- {summ['last30'][1]:.1f}  turns {summ['turns']:.1f}  ms {summ['ms']:.3f}  "
              f"{time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
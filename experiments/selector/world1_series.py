"""world1_series.py: the first world (25 actions) with the selector and the methods of run.py, in parallel.
python world1_series.py N_PARTNERS WORKERS method ...  ->  results/w1_<method>.json"""
import os
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np

RULES = {"a2_wrong": -0.25, "a3_wrong": -0.25, "context_wrong": -0.25, "loss_factor": 1.0, "fade_factor": 0.6,
         "recency": [1.0, 1.0, 1.0, 1.0]}
CACHE = "results/conjecture_cache_qwen3_8b.json"


def load_cache():
    """{rounded start state tuple: conjecture matrix M0 (numpy array)} from CACHE."""
    with open(CACHE, encoding="utf8") as f:
        return {tuple(json.loads(k)): np.array(v[0]) for k, v in json.load(f).items()}


def one(job):
    """job = (method, r, i, n_partners). Play partner i (0-based) in run r; return a dict (see below)."""
    import run
    from world import load_effects, make_partners, permutation, PermutedPartner, episode_setup
    from learners import N_FEAT
    from selector_policy import SelectorPolicy
    warnings.simplefilter("ignore")
    method, r, i, n_partners = job
    eff = load_effects()
    V = eff["variables"]
    texts = [a["text"] for a in eff["actions"]]
    ids0 = [a["id"] for a in eff["actions"]]
    K = len(texts)
    partners = make_partners(eff, n_partners)
    perm = permutation(K, "partner1", i)
    pp = PermutedPartner(partners[i], perm)
    shown = [texts[k] for k in perm]
    ids = [ids0[k] for k in perm]
    cache = load_cache()

    def conj(s):
        key = tuple(round(float(x), 6) for x in s)
        return run.permute_prior(cache[key], perm), 0.0      # KeyError if missing: do not ask any LLM

    seed = r * 10007 + i
    if method in ("linucb", "conjecture-ucb", "forecast-optimistic", "conjecture-optimistic"):
        pol = run.build([method], seed, K, V, shown, None, conj, None)[method]
    elif method in ("selector", "selector-order", "selector-bandit"):
        mode = "select" if method == "selector" else method[len("selector-"):]
        s0 = episode_setup(eff, i, 0)[0]
        M0 = conj(s0)[0]
        pol = SelectorPolicy("selector", V, ids, shown, RULES, seed=seed, mode=mode, width=20)
        pol.mean_effect = M0[::N_FEAT]
        pol.sd[6] = 1.0
        pol.tau = pol.chance = 0.0
    elif method.startswith("nsel-"):                 # selector_policy_n variants (selector_variants.py)
        from selector_policy_n import SelectorPolicy as SelectorN
        from selector_variants import VARIANTS
        v = dict(VARIANTS[method[len("nsel-"):]])
        node_extra = v.pop("node_extra", {})
        if "nodes" in v["arms"]:                        # Qwen4's first guess of the conditions, raise_double off
            with open("results/qc_w1.json", encoding="utf8") as fh:
                v["node_kwargs"] = {"conditions": json.load(fh), "raise_double": False, **node_extra}
        s0 = episode_setup(eff, i, 0)[0]
        M0 = conj(s0)[0]
        pol = SelectorN("selector", V, ids, shown, RULES, seed=seed, width=20, **v)
        pol.mean_effect = M0[::N_FEAT]
        pol.set_sd(6, 1.0)
        pol.tau = pol.chance = 0.0
    else:
        raise ValueError(f"unknown method {method!r}")
    t0 = time.perf_counter()
    eps = run.play_partner(pol, pp, i, eff)
    wall = time.perf_counter() - t0
    return {"method": method, "run": r, "partner": i,
            "succ": [int(e["success"]) for e in eps],
            "ms": [m for e in eps for m in e["ms"]],
            "obs_ms": getattr(pol, "observe_ms", None),
            "choice": getattr(pol, "choice_log", None),
            "freeze": getattr(pol, "freeze_log", None), "elect": getattr(pol, "elect_log", None),
            "noop_avoided": getattr(pol, "noop_avoided", None),
            "wall_s": wall}


def main():
    n_partners, workers = int(sys.argv[1]), int(sys.argv[2])
    methods = sys.argv[3:]
    jobs = [(m, r, i, n_partners) for m in methods for r in (0, 1) for i in range(n_partners)]
    t_start = time.perf_counter()
    with ProcessPoolExecutor(workers) as ex:
        results = list(ex.map(one, jobs, chunksize=4))
    os.makedirs("results", exist_ok=True)
    for m in methods:
        res = [res for res in results if res["method"] == m]
        with open(f"results/w1_{m}.json", "w", encoding="utf8") as fh:
            json.dump({"method": m, "n_partners": n_partners, "res": res}, fh)
        mean = float(np.mean([s for r in res for s in r["succ"]]))
        med = float(np.median([x for r in res for x in r["ms"]]))
        print(f"{m}: success {100 * mean:.1f} %  act ms median {med:.2f}  {time.perf_counter() - t_start:.0f} s",
              flush=True)


if __name__ == "__main__":
    main()
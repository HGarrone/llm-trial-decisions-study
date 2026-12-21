"""
Decisions by trial: an agent brings a partner to a goal state by choosing actions, and learns from its own trials.

Every policy meets the same partners, episodes, start states, goals and noise (see world.py). Per episode: success
(goal reached within MAX_STEPS), steps, final distance to the goal and wrong actions (actions after which the distance
to the goal grew). The knowledge about a partner is kept across its EPISODES episodes (learning curve) and forgotten
for the next partner.

Uncertainty (Type A, as in the GUM): repeatability over runs and finite set of partners by bootstrap over partners,
combined in quadrature, U = 2 u_c. Differences between policies are paired by partner (bootstrap) with a sign-flip
test.

    python experiments/action/run.py --partners 120 --runs 2
    python experiments/action/run.py --world chain ...    (the chain world: effects_chain.json, antibandit.py)
"""
import argparse
import json
import math
import os
import statistics
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")                      # small matrices: one BLAS thread is ~80x faster
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import policies  # noqa: E402
from antibandit import RULES as CHAIN_RULES, ChainPartner  # noqa: E402
from chain_policies import (ForecastPlanPolicy, OraclePlanPolicy, RuleInfo, generic_features,  # noqa: E402
                            learnb_features, told_features)
from learners import N_FEAT, similarity_matrix  # noqa: E402
from policies import (QUESTION, TASK, ConjectureUCBPolicy, DigestLLMPolicy, ExploreThenLLMPolicy,  # noqa: E402
                      FewShotLLMPolicy, OptimisticDigestPolicy, ShortlistLLMPolicy,
                      ForecastPolicy, LinUCBPolicy, LLMPolicy, OptimisticForecastPolicy, OraclePolicy,
                      RandomPolicy, conjecture)
from refute_policy import RefutePlanPolicy  # noqa: E402
from feedback_policy import FeedbackPolicy  # noqa: E402
from dkv_policy import DecideKVPlanPolicy  # noqa: E402
from tree_policy import TreePlanPolicy  # noqa: E402
from chronos_policy import ChronosGreedyPolicy  # noqa: E402
CHRONOS = []      # the Chronos-2 pipeline, loaded once on first use
from tied_refute import TiedRefutePolicy  # noqa: E402
from world import (EPISODES, MAX_STEPS, PermutedPartner, demonstrations, episode_setup,  # noqa: E402
                   goal_distance, load_effects, make_partners, permutation)

B = 2000
ALL = "random,forecast,linucb,llm-zero,llm-history,llm-evidence,conjecture,conjecture-analogy,oracle"
REFS = ("forecast", "llm-zero", "linucb")
METRICS = ("success", "cold", "steps", "wrong_rate", "wrong_first", "d_final")


def embeddings(texts, model):
    """Text embeddings of the actions, cached in results/action_embeddings.npy."""
    path = os.path.join(HERE, "results", "action_embeddings.npy")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        e = np.load(path)
        if e.shape[0] == len(texts):
            return e
    from decidekv.llamacpp import LlamaCppEncoder              # only when the embeddings are not cached
    enc = LlamaCppEncoder(model)
    try:
        e = np.asarray(enc(texts), dtype=np.float64)
    finally:
        enc.close()
    np.save(path, e)
    return e


def play_partner(policy, partner, index, effects, demos=(), episodes=EPISODES):
    """All the episodes of one partner with one policy: a list of episode dicts. The demonstrations, if any, are given
    to the policy as observed trials before the first episode."""
    V = effects["variables"]
    if isinstance(policy, (OraclePolicy, OraclePlanPolicy)):
        policy.partner = partner
    policy.new_partner()
    margin = getattr(partner, "error_margin", 0.0) + 1e-9
    max_errors = getattr(partner, "max_errors", None)
    if hasattr(partner, "reset"):
        partner.reset()
    if demos:
        s0, g0, _ = episode_setup(effects, index, 0)
        policy.start_episode(s0, effects["goals"][g0])
        for s, gi, a, s1 in demos:
            policy.observe(s, a, s1, effects["goals"][gi])
    out = []
    for e in range(episodes):
        s, g, z = episode_setup(effects, index, e)
        goal = effects["goals"][g]
        if hasattr(partner, "reset"):
            partner.reset()
        policies.RECENT.clear()
        policy.start_episode(s, goal)
        rec = {
            "episode": e,
            "goal": g,
            "d0": goal_distance(s, goal, V),
            "wrong": 0,
            "actions": [],
            "ms": []
        }
        for t in range(len(z)):
            d = goal_distance(s, goal, V)
            if d == 0:
                break
            t0 = time.perf_counter()
            k = policy.act(s, goal)
            rec["ms"].append(1000 * (time.perf_counter() - t0))
            s2 = partner.step(s, k, z[t])
            policy.observe(s, k, s2, goal)
            policies.RECENT.insert(0, partner.texts[k])
            rec["actions"].append(int(k))
            s = s2
            if goal_distance(s2, goal, V) > d + margin:
                rec["wrong"] += 1
                if max_errors is not None and rec["wrong"] >= max_errors:
                    break                         # the partner walks away: the episode is lost
        rec["d_final"] = goal_distance(s, goal, V)
        rec["success"] = int(rec["d_final"] == 0)
        rec["steps"] = len(rec["actions"])
        out.append(rec)
    return out


def per_partner(run, metric, sel):
    """One value per selected partner (indices sel) of one run (a list over partners of episode lists)."""
    vals = []
    for i in sel:
        eps = run[i]
        if metric == "success":
            val = np.mean([ep["success"] for ep in eps])
        elif metric == "cold":
            val = eps[0]["success"]
        elif metric == "steps":
            val = np.mean([ep["steps"] for ep in eps])
        elif metric == "wrong_rate":
            wrong = sum(ep["wrong"] for ep in eps)
            steps = sum(ep["steps"] for ep in eps)
            val = wrong / max(1, steps)
        elif metric == "wrong_first":
            val = eps[0]["wrong"]
        elif metric == "d_final":
            val = np.mean([ep["d_final"] for ep in eps])
        else:
            e = int(metric[2:])
            val = eps[e]["success"]
        vals.append(float(val))
    return np.array(vals, dtype=np.float64)


def stat(runs, metric, sel):
    """Value and Type A uncertainty of a metric over the selected partners."""
    rng = np.random.default_rng(0)
    per_run = [float(per_partner(r, metric, sel).mean()) for r in runs]
    g = np.mean([per_partner(r, metric, sel) for r in runs], axis=0)
    n = len(g)
    idx = rng.integers(0, n, size=(B, n))
    u_test = float(np.std(g[idx].mean(axis=1), ddof=1))
    u_rep = statistics.stdev(per_run) if len(per_run) > 1 else 0.0
    u_c = math.sqrt(u_test ** 2 + u_rep ** 2)
    return {
        "value": statistics.mean(per_run),
        "U": 2 * u_c,
        "u_test": u_test,
        "u_rep": u_rep,
        "per_run": per_run
    }


def time_stat(runs, sel):
    """Median ms per decision and its Type A uncertainty (bootstrap over partners of run 0)."""
    rng = np.random.default_rng(0)
    per_run = [
        float(np.median([m for i in sel for ep in r[i] for m in ep["ms"]] or [0.0]))
        for r in runs
    ]
    lists = [
        np.array([m for ep in runs[0][i] for m in ep["ms"]], dtype=np.float64)
        for i in sel
    ]
    n = len(lists)
    boot = []
    for _ in range(B):
        pick = rng.integers(0, n, size=n)
        allm = np.concatenate([lists[j] for j in pick])
        boot.append(float(np.median(allm)) if len(allm) else 0.0)
    u_test = float(np.std(boot, ddof=1))
    u_rep = statistics.stdev(per_run) if len(per_run) > 1 else 0.0
    u_c = math.sqrt(u_test ** 2 + u_rep ** 2)
    return {
        "value": statistics.mean(per_run),
        "U": 2 * u_c,
        "u_test": u_test,
        "u_rep": u_rep,
        "per_run": per_run
    }


def summary(runs, rhos):
    """All metrics, for all partners and for every value of rho."""
    n_ep = len(runs[0][0])
    groups = {"all": list(range(len(rhos)))}
    for r in sorted(set(rhos)):
        groups[f"rho={r:g}"] = [i for i, x in enumerate(rhos) if abs(x - r) < 1e-9]
    out = {}
    for name, sel in groups.items():
        d = {m: stat(runs, m, sel) for m in METRICS}
        for e in range(n_ep):
            d[f"ep{e}"] = stat(runs, f"ep{e}", sel)
        d["ms"] = time_stat(runs, sel)
        out[name] = d
    return out


def paired(runs_a, runs_b, metric, sel):
    """Difference a - b of a metric on the same partners: paired bootstrap, repeatability, sign-flip test."""
    rng = np.random.default_rng(1)
    a = np.mean([per_partner(r, metric, sel) for r in runs_a], axis=0)
    b = np.mean([per_partner(r, metric, sel) for r in runs_b], axis=0)
    d = a - b
    n = len(d)
    idx = rng.integers(0, n, size=(B, n))
    diff = float(d.mean())
    u_test = float(np.std(d[idx].mean(axis=1), ddof=1))
    per_run = [
        float(per_partner(ra, metric, sel).mean() - per_partner(rb, metric, sel).mean())
        for ra, rb in zip(runs_a, runs_b)
    ]
    u_rep = statistics.stdev(per_run) if len(per_run) > 1 else 0.0
    u_c = math.sqrt(u_test ** 2 + u_rep ** 2)
    flips = rng.choice([-1.0, 1.0], size=(10000, n))
    p = (int(np.sum(np.abs((flips * d).mean(axis=1)) >= abs(diff) - 1e-12)) + 1) / 10001
    return {
        "diff": diff,
        "U": 2 * u_c,
        "p_signflip": p
    }


def comparisons(runs, rhos):
    """Every policy against every reference policy of REFS that was run: success and cold start (all partners),
    success for every rho."""
    out = {}
    allp = list(range(len(rhos)))
    for ref in REFS:
        if ref not in runs:
            continue
        for name in runs:
            if name == ref:
                continue
            by_rho = {
                f"rho={r:g}": paired(
                    runs[name], runs[ref], "success",
                    [i for i, x in enumerate(rhos) if abs(x - r) < 1e-9]
                )
                for r in sorted(set(rhos))
            }
            out[f"{name}-{ref}"] = {
                "success": paired(runs[name], runs[ref], "success", allp),
                "cold": paired(runs[name], runs[ref], "cold", allp),
                "wrong_rate": paired(runs[name], runs[ref], "wrong_rate", allp),
                "success_by_rho": by_rho
            }
    return out


def permute_prior(M0, perm):
    """A prior mean in the original action order, rearranged for the shown order (block j = block perm[j])."""
    K = len(perm)
    B = np.asarray(M0, dtype=np.float64).reshape(K, N_FEAT, -1)
    return B[list(perm)].reshape(K * N_FEAT, -1)


def build(names, seed, n_actions, variables, texts, idx, conjecturer, sim, info=None,
          guess_infos=None, priors=None, ids=None):
    """New policy objects (seed: base of their random seeds; info: the RuleInfo of the chain world, for the told
    planner)."""
    policies = {}
    for name in names:
        if name == "forecast-plan":
            policies[name] = ForecastPlanPolicy(name, n_actions, variables,
                                                lambda s, j, m: generic_features(s, j, m, n_actions),
                                                seed=1000 * seed + 7)
        elif name == "forecast-plan-told":
            policies[name] = ForecastPlanPolicy(name, n_actions, variables,
                                                lambda s, j, m: told_features(s, j, m, info), info=info,
                                                seed=1000 * seed + 8)
        elif name.startswith("forecast-plan-told-no-"):
            part = name[len("forecast-plan-told-no-"):]
            x = info.without(part)
            policies[name] = ForecastPlanPolicy(name, n_actions, variables,
                                                lambda s, j, m, i=x: told_features(s, j, m, i),
                                                info=x, seed=1000 * seed + 8)
        elif name == "forecast-plan-told-learnb":
            policies[name] = ForecastPlanPolicy(name, n_actions, variables,
                                                lambda s, j, m, i=info: learnb_features(s, j, m, i),
                                                info=info, seed=1000 * seed + 8)
        elif name.startswith("forecast-plan-llmform-"):
            rest = name[len("forecast-plan-llmform-"):]
            if rest.endswith("-learnb"):
                tag = rest[:-len("-learnb")]
                feat = learnb_features
            else:
                tag = rest
                feat = told_features
            if guess_infos is None or tag not in guess_infos:
                raise KeyError(f"no guess info for tag '{tag}' (name '{name}')")
            x = guess_infos[tag]
            policies[name] = ForecastPlanPolicy(name, n_actions, variables,
                                                lambda s, j, m, i=x, f=feat: f(s, j, m, i),
                                                info=x, seed=1000 * seed + 8)
        elif name.startswith("forecast-plan-refute-"):
            tag = name[len("forecast-plan-refute-"):]
            if tag != "uniform" and (priors is None or tag not in priors):
                raise KeyError(f"no prior answers for tag '{tag}' (name '{name}')")
            policies[name] = RefutePlanPolicy(name, n_actions, variables, ids, texts, info.recency, info.fade_factor,
                                              answers=None if tag == "uniform" else priors[tag],
                                              seed=1000 * seed + 8)
        elif name.startswith("forecast-plan-tied-"):
            tag = name[len("forecast-plan-tied-"):]
            if tag != "uniform" and (priors is None or tag not in priors):
                raise KeyError(f"no prior answers for tag '{tag}' (name '{name}')")
            policies[name] = TiedRefutePolicy(name, variables, ids, texts, info.rules,
                                              answers=None if tag == "uniform" else priors[tag],
                                              seed=1000 * seed + 8)
        elif name.startswith("forecast-plan-fb"):                    # forecast-plan-fb<reaction|success>[frozen]-<tag>
            kind, tag = name[len("forecast-plan-fb"):].split("-", 1)
            policies[name] = FeedbackPolicy(name, variables, ids, texts, info.rules,
                                            answers=None if tag == "uniform" else priors[tag], seed=1000 * seed + 8,
                                            feedback=kind.replace("frozen", ""), learn="frozen" not in kind)
        elif name.startswith("forecast-plan-dkv"):                   # forecast-plan-dkv<always|unsure>-<tag>: DecideKV picks among the plans
            kind, tag = name[len("forecast-plan-dkv"):].split("-", 1)
            policies[name] = DecideKVPlanPolicy(name, variables, ids, texts, info.rules, answers=priors[tag],
                                                seed=1000 * seed + 8, idx=idx, mode=kind)
        elif name == "forecast-plan-trees":                            # regression trees learn the effects, no rule hypotheses
            policies[name] = TreePlanPolicy(name, variables, n_actions, seed=1000 * seed + 8)
        elif name == "forecast-chronos":                               # Chronos-2 forecasts the next state, one action ahead
            if not CHRONOS:
                from chronos import Chronos2Pipeline
                CHRONOS.append(Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu"))
            policies[name] = ChronosGreedyPolicy(name, variables, n_actions, CHRONOS[0], seed=1000 * seed + 8)
        elif name == "oracle-plan":
            policies[name] = OraclePlanPolicy(variables)
        elif name == "hybrid-explore":
            policies[name] = ExploreThenLLMPolicy(idx, texts, variables)
        elif name == "hybrid-optimistic-digest":
            policies[name] = OptimisticDigestPolicy(idx, texts, variables, conjecturer)
        elif name == "hybrid-shortlist":
            policies[name] = ShortlistLLMPolicy(idx, texts, variables)
        elif name == "llm-fewshot":
            policies[name] = FewShotLLMPolicy(idx, texts, variables)
        elif name == "llm-digest":
            policies[name] = DigestLLMPolicy(idx, texts, variables)
        elif name.startswith("llm-"):
            policies[name] = LLMPolicy(idx, texts, variables, name[4:])
        elif name == "random":
            policies[name] = RandomPolicy(n_actions, 1000 * seed + 1)
        elif name == "forecast":
            policies[name] = ForecastPolicy("forecast", n_actions, variables, 1000 * seed + 2)
        elif name == "linucb":
            policies[name] = LinUCBPolicy(n_actions, variables)
        elif name == "conjecture":
            policies[name] = ForecastPolicy("conjecture", n_actions, variables, 1000 * seed + 3,
                                            conjecturer=conjecturer)
        elif name == "conjecture-analogy":
            policies[name] = ForecastPolicy("conjecture-analogy", n_actions, variables, 1000 * seed + 4,
                                            conjecturer=conjecturer, similarity=sim)
        elif name == "forecast-optimistic":
            policies[name] = OptimisticForecastPolicy("forecast-optimistic", n_actions, variables)
        elif name == "conjecture-optimistic":
            policies[name] = OptimisticForecastPolicy("conjecture-optimistic", n_actions, variables,
                                                      conjecturer=conjecturer)
        elif name == "conjecture-ucb":
            policies[name] = ConjectureUCBPolicy(n_actions, variables, conjecturer)
        elif name == "oracle":
            policies[name] = OraclePolicy(variables)
        else:
            raise ValueError(f"unknown policy {name!r}")
    return policies


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--partners", type=int, default=120)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--policies", type=str, default=ALL)
    parser.add_argument("--model", type=str, default="qwen3:8b")
    parser.add_argument("--embed", type=str, default="qwen3-embedding:4b")
    parser.add_argument("--order", type=str, default="orig")
    parser.add_argument("--demos", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--out", type=str, default="action_qwen3_8b.json")
    parser.add_argument("--resident", type=int, default=7)
    parser.add_argument("--world", choices=("social", "chain"), default="social")
    warnings.simplefilter("ignore")
    a = parser.parse_args()
    names = a.policies.split(",")
    chain = a.world == "chain"
    eff = load_effects(os.path.join(HERE, "effects_chain.json")) if chain else load_effects()
    policies.SHOW_RECENT = 4 if chain else 0
    V = eff["variables"]
    texts = [x["text"] for x in eff["actions"]]
    K = len(texts)
    partners = make_partners(eff, a.partners)
    rhos = [p.rho for p in partners]
    per_partner = a.order.startswith("partner")
    sim = similarity_matrix(embeddings(texts, a.embed)) if "conjecture-analogy" in names else None
    need = any(n.startswith(("llm", "hybrid")) for n in names)    # conjectures alone may all be in the cache
    path = os.path.join(HERE, "results", a.out)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if need:                                                     # only when an LLM is really asked
        from decidekv import KV
    kv = KV(a.model, n_ctx=8192, kv_type="q8_0", resident=a.resident) if need else None
    lazy = {"kv": kv}

    def get_kv():
        """The LLM, started the first time a conjecture is not in the cache (with the same warm-up)."""
        if lazy["kv"] is None:
            from decidekv import KV
            lazy["kv"] = KV(a.model, n_ctx=8192, kv_type="q8_0", resident=a.resident)
            conjecture(lazy["kv"], texts, V, np.full(5, 5.0))
        return lazy["kv"]
    world_tag = "_chain" if chain else ""
    cache_path = os.path.join(HERE, "results",
                              f"conjecture_cache{world_tag}_{a.model.replace(':', '_').replace('/', '_')}.json")
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf8") as f:
            cache = {tuple(json.loads(k)): (np.array(v[0]), v[1]) for k, v in json.load(f).items()}
    runs = {n: [] for n in names}
    t_start = time.perf_counter()


    def save_cache():
        with open(cache_path, "w", encoding="utf8") as f:
            json.dump({json.dumps(list(k)): [v[0].tolist(), v[1]] for k, v in cache.items()}, f)

    def conjecturer(s):
        key = tuple(round(float(x), 6) for x in s)
        if key not in cache:
            cache[key] = conjecture(get_kv(), texts, V, s)
            save_cache()
        return cache[key]


    def make(perm, seed, use):
        """Policies (only the names in `use`) that see the actions in the order perm."""
        shown = [texts[k] for k in perm]
        idx = None
        if any(n.startswith("llm") or n.startswith("hybrid") for n in use):
            idx = kv.index(shown, task=TASK, question=QUESTION, noun="action", state_label="Situation")
            idx.choose("warm-up")

        def conj(s):
            M0, ms = conjecturer(s)
            return permute_prior(M0, perm), ms

        sim_p = sim[np.ix_(perm, perm)] if sim is not None else None
        info = RuleInfo(eff, [eff["actions"][k]["id"] for k in perm], V) if chain else None
        return build(use, seed, K, V, shown, idx, conj, sim_p, info)


    try:
        if kv is not None:
            conjecture(kv, texts, V, np.full(5, 5.0))
        for r in range(a.runs):
            glob = None if per_partner else make(permutation(K, a.order), r, names)
            for name in names:
                res = []
                for i, p in enumerate(partners):
                    perm = permutation(K, a.order, i)
                    pp = ChainPartner(p, perm, eff, CHAIN_RULES) if chain else PermutedPartner(p, perm)
                    pols = glob if glob is not None else make(perm, r * 10007 + i, [name])
                    demos = demonstrations(eff, pp, i, a.demos)
                    res.append(play_partner(pols[name], pp, i, eff, demos, a.episodes))
                    if (i + 1) % 10 == 0:
                        print(f"  run {r + 1} {name}: {i + 1}/{len(partners)} partners, "
                              f"{(time.perf_counter() - t_start) / 60:.1f} min", flush=True)
                runs[name].append(res)
                ok = np.mean([ep["success"] for pr in res for ep in pr])
                cold = np.mean([pr[0]["success"] for pr in res])
                ms = np.median([m for pr in res for ep in pr for m in ep["ms"]])
                print(f"run {r + 1}/{a.runs} {name}: success {ok:.3f} cold {cold:.3f} ms {ms:.1f}", flush=True)
                with open(path, "w", encoding="utf8") as f:
                    json.dump({"partial": True, "raw": runs}, f)
    finally:
        if lazy["kv"] is not None:
            lazy["kv"].close()
        save_cache()

    conj_ms = [v[1] for v in cache.values()]
    res = {
        "model": a.model,
        "partners": a.partners,
        "runs": a.runs,
        "order": a.order,
        "demos": a.demos,
        "episodes": a.episodes,
        "world": a.world,
        "max_steps": eff.get("max_steps", MAX_STEPS),
        "rhos": rhos,
        "conjecture_ms_median": float(np.median(conj_ms)) if conj_ms else None,
        "summary": {n: summary(runs[n], rhos) for n in names},
        "paired": comparisons(runs, rhos),
        "raw": runs
    }
    with open(path, "w", encoding="utf8") as f:
        json.dump(res, f, indent=1)
    for name in names:
        g = res["summary"][name]["all"]
        s, c, w, m = g["success"], g["cold"], g["wrong_rate"], g["ms"]
        print(f"{name}: success {100 * s['value']:.1f} +- {100 * s['U']:.1f} %, cold {100 * c['value']:.1f} +- "
              f"{100 * c['U']:.1f} %, wrong_rate {100 * w['value']:.1f} +- {100 * w['U']:.1f} %, "
              f"ms {m['value']:.1f} +- {m['U']:.1f}", flush=True)
    for key, val in res["paired"].items():
        s = val["success"]
        print(f"{key}: success diff {100 * s['diff']:+.1f} +- {100 * s['U']:.1f} points, p={s['p_signflip']:.4f}",
              flush=True)


if __name__ == "__main__":
    main()

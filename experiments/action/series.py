"""series.py — chain world: the same task repeated.

A "series" is one task repeated: one partner, one goal, start states
close together. One policy is created per series (new_partner() is called
once per series, never reset between attempts), so it keeps what it learns
across the whole series.
"""

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import policies  # noqa: E402
from antibandit import RULES, ChainPartner  # noqa: E402
from chain_policies import BayesLinearPerAction, RuleInfo, OraclePlanPolicy, rule_info_from_guess  # noqa: E402
from policies import QUESTION, TASK, OraclePolicy  # noqa: E402
from run import build  # noqa: E402
from world import episode_setup, goal_distance, load_effects, make_partners, permutation  # noqa: E402


def series_setup(eff, s):
    """Return goal_index and base_state for series s."""
    goal_index = s % len(eff["goals"])
    base_state = episode_setup(eff, s, 0)[0]
    return goal_index, base_state


def attempt_start(eff, base, goal, s, a, jitter, seed):
    """Draw a clipped start state (distance > 0) and the noise row."""
    rng = np.random.default_rng([seed, 1000 + s, a])
    V = eff["variables"]
    start = None
    for _ in range(100):
        cand = np.clip(base + rng.uniform(-jitter, jitter, 5), 0, 10)
        if goal_distance(cand, goal, V) > 0:
            start = cand
            break
    if start is None:
        raise RuntimeError("could not draw a start state far enough from goal")
    noise = rng.standard_normal((eff.get("max_steps", 16), 5))
    return start, noise


def play_attempt(policy, partner, s0, goal, z, V):
    """Play one attempt and return the recorded statistics."""
    partner.reset()
    policies.RECENT.clear()
    policy.start_episode(s0, goal)
    margin = getattr(partner, "error_margin", 0.0) + 1e-9
    max_errors = getattr(partner, "max_errors", None)
    s = np.asarray(s0, dtype=np.float64)
    rec = {"d0": goal_distance(s, goal, V), "wrong": 0, "actions": [], "ms": []}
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
                break
    rec["d_final"] = goal_distance(s, goal, V)
    rec["success"] = int(rec["d_final"] == 0)
    rec["steps"] = len(rec["actions"])
    return rec


def lock_in(successes, window=10, level=0.5):
    """Return the smallest attempt index a such that, for every b with a <= b <= n - window,
    the mean success of attempts b..b+window-1 is >= level; None if the window starting at
    n - window has mean < level (or the series is too short)."""
    n = len(successes)
    if n < window:
        return None
    means = [float(np.mean(successes[b:b + window])) for b in range(n - window + 1)]
    if means[-1] < level:
        return None
    for a in range(n - window + 1):
        if all(m >= level for m in means[a:]):
            return a
    return None


def run_series(name, s, eff, partners, args, guesses, priors=None):
    """Run one series of attempts for a policy and return the attempt records."""
    K = len(eff["actions"])
    V = eff["variables"]
    perm = permutation(K, args.order, s)
    cp = ChainPartner(partners[s], perm, eff, RULES)
    ids = [eff["actions"][k]["id"] for k in perm]
    texts = [eff["actions"][k]["text"] for k in perm]
    info = RuleInfo(eff, ids, V)
    info.rules.update(json.loads(args.believe))            # what the refutation believes about the penalties
    guess_infos = {tag: rule_info_from_guess(g if isinstance(g, dict) else g[s % len(g)], eff, ids, V)
                   for tag, g in guesses.items()}   # a list holds one guess per series
    idx = None
    if name.startswith("llm") or ("-dkv" in name and "dkvnever" not in name):                     # the LLM chooses (DecideKV, one model)
        task = TASK + (" " + eff["context"] if "context" in eff else "")
        idx = args.kv.index(texts, task=task, question=QUESTION, noun="action", state_label="Situation")
        idx.choose("warm-up")
    pol = build([name], 1000 * args.seed + s, K, V, texts, idx, None, None, info,
                guess_infos=guess_infos, priors=priors, ids=ids)[name]
    if isinstance(pol, (OraclePolicy, OraclePlanPolicy)):
        pol.partner = cp
    if args.width and hasattr(pol, "width"):
        pol.width = args.width
    if args.effect_prior and hasattr(pol, "prior"):                    # the trees learn the residual over the LLM's guess
        with open(args.effect_prior, encoding="utf8") as fh:
            guess = json.load(fh)["effects"]
        pol.prior = np.array([guess[i] for i in ids])
    if args.effect_prior and hasattr(pol, "sd"):                       # the LLM's guess of the effects (effect_guess.py)
        with open(args.effect_prior, encoding="utf8") as fh:
            guess = json.load(fh)["effects"]
        pol.mean_effect, pol.sd[6] = np.array([guess[i] for i in ids]), 1.0
    if hasattr(pol, "sd"):
        pol.tau = pol.chance = args.tau
    BayesLinearPerAction.tau = args.tau
    if name == "linucb":
        pol.alpha = args.tau
    if args.depth and hasattr(pol, "depth"):
        pol.depth = args.depth
    pol.new_partner()
    gi, base = series_setup(eff, s)
    goal = eff["goals"][gi]
    runs = []
    for a in range(args.attempts):
        start, noise = attempt_start(eff, base, goal, s, a, args.jitter, args.seed)
        runs.append(play_attempt(pol, cp, start, goal, noise, V))
    return runs


def _block_stat(runs, lo, hi, rng, n_boot=2000):
    """Mean success over series in [lo, hi) and a 2x std bootstrap bound."""
    n = len(runs)
    per_series = np.array([np.mean([r["success"] for r in runs[i][lo:hi]]) for i in range(n)], dtype=np.float64)
    value = float(np.mean(per_series))
    boot = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        boot[b] = np.mean([np.mean([runs[i][j]["success"] for j in range(lo, hi)]) for i in idx])
    U = float(2.0 * np.std(boot, ddof=1))
    return value, U


def summarize(runs, block, rng):
    """Summarize series-runs into curve, last, last30, all, wrong, first_success, lock_in and ms."""
    n_series = len(runs)
    attempts = len(runs[0])
    n_blocks = int(np.ceil(attempts / block))
    slices = [(i * block, min((i + 1) * block, attempts)) for i in range(n_blocks)]
    curve = []
    for lo, hi in slices:
        value, U = _block_stat(runs, lo, hi, rng)
        curve.append({"value": value, "U": U})
    lo, hi = slices[-1]
    last_value, last_U = _block_stat(runs, lo, hi, rng)
    lo30, hi30 = max(0, attempts - 30), attempts
    last30_value, last30_U = _block_stat(runs, lo30, hi30, rng)
    all_value, all_U = _block_stat(runs, 0, attempts, rng)
    wrong = float(np.mean([r["wrong"] for i in range(n_series) for r in runs[i]]))
    first_success = []
    lock_in_list = []
    for i in range(n_series):
        fs = None
        for j, r in enumerate(runs[i]):
            if r["success"]:
                fs = j
                break
        first_success.append(fs)
        lock_in_list.append(lock_in([r["success"] for r in runs[i]]))
    times = [r["ms"] for i in range(n_series) for r in runs[i]]
    flat = [t for row in times for t in row]
    ms = float(np.median(flat)) if flat else 0.0
    boot_ms = np.empty(2000, dtype=np.float64)
    for b in range(2000):
        idx = rng.integers(0, n_series, n_series)
        pool = [t for i in idx for r in runs[i] for t in r["ms"]]
        boot_ms[b] = np.median(pool) if pool else 0.0
    ms_U = float(2.0 * np.std(boot_ms, ddof=1))
    return {
        "curve": curve,
        "last": {"value": last_value, "U": last_U},
        "last30": {"value": last30_value, "U": last30_U},
        "all": {"value": all_value, "U": all_U},
        "wrong_per_attempt": wrong,
        "first_success": first_success,
        "lock_in": lock_in_list,
        "ms": ms,
        "ms_U": ms_U,
    }


def main():
    """Parse arguments and run the series."""
    warnings.simplefilter("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("--series", type=int, default=12)
    parser.add_argument("--first", type=int, default=0, help="index of the first series")
    parser.add_argument("--attempts", type=int, default=100)
    parser.add_argument("--jitter", type=float, default=0.3)
    parser.add_argument("--order", type=str, default="partner1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--policies", type=str,
                        default="random,linucb,forecast-optimistic,forecast-plan,forecast-plan-told,oracle,oracle-plan")
    parser.add_argument("--effects", default="effects_chain.json", help="the world file")
    parser.add_argument("--width", type=int, default=0, help="beam width of every planner (0: their default)")
    parser.add_argument("--model", default="qwen3:8b", help="model of the llm-* policies")
    parser.add_argument("--guess", type=str, default="")
    parser.add_argument("--effect-prior", default="", help="JSON of effect_guess.py: prior mean of the effects (refutation)")
    parser.add_argument("--tau", type=float, default=1.0, help="randomness of the refutation's samples")
    parser.add_argument("--depth", type=int, default=0, help="how many actions ahead the planners look (0: their default)")
    parser.add_argument("--believe", default="{}", help="JSON: penalties the refutation believes (the world keeps its own)")
    parser.add_argument("--prior", type=str, default="",
                        help="tag=path items: probe JSON files whose runs[0]['answers'] are the prior of refute-<tag>")
    parser.add_argument("--out", type=str, default="series_chain.json")
    args = parser.parse_args()

    policies.SHOW_RECENT = 4
    eff = load_effects(os.path.join(HERE, args.effects))
    partners = make_partners(eff, args.first + args.series)
    rng = np.random.default_rng(0)

    guesses = {}
    if args.guess:
        for item in args.guess.split(","):
            item = item.strip()
            if not item:
                continue
            tag, _, path = item.partition("=")
            with open(path, "r", encoding="utf8") as fh:
                content = json.load(fh)
                guesses[tag.strip()] = content["guesses"] if "guesses" in content else content["guess"]

    priors = {}
    for item in filter(None, (x.strip() for x in args.prior.split(","))):
        tag, _, path = item.partition("=")
        with open(path, "r", encoding="utf8") as fh:
            priors[tag.strip()] = json.load(fh)["runs"][0]["answers"]

    names = args.policies.split(",")
    summaries = {}
    raws = {}
    out_dir = os.path.join(HERE, "results")
    os.makedirs(out_dir, exist_ok=True)

    if any(n.startswith("llm") or "-dkv" in n for n in names):
        from decidekv import KV
        args.kv = KV(args.model, n_ctx=8192, kv_type="q8_0", resident=7)
    for name in names:
        t0 = time.perf_counter()
        runs = [run_series(name, s, eff, partners, args, guesses, priors)
                for s in range(args.first, args.first + args.series)]
        wall_s = time.perf_counter() - t0
        summary = summarize(runs, 10, rng)
        summary["wall_s"] = wall_s
        summaries[name] = summary
        raws[name] = runs
        fs_str = "[" + ", ".join(str(x) if x is not None else "null" for x in summary["first_success"]) + "]"
        lock_str = "[" + ", ".join(str(x) if x is not None else "null" for x in summary["lock_in"]) + "]"
        curve_vals = " ".join(f"{c['value']:.2f}" for c in summary["curve"])
        l30_v = summary["last30"]["value"]
        l30_U = summary["last30"]["U"]
        line = (
            f"{name}: blocks {curve_vals} last {summary['last']['value']:.2f} "
            f"+- {summary['last']['U']:.2f}  last30 {l30_v:.3f} +- {l30_U:.3f}"
            f"  all {summary['all']['value']:.2f}  wrong/attempt {summary['wrong_per_attempt']:.1f}"
            f"  first success {fs_str}  lock-in {lock_str}  ms {summary['ms']:.1f}"
            f"  wall {wall_s:.0f} s"
        )
        print(line, flush=True)
        with open(os.path.join(out_dir, args.out), "w", encoding="utf8") as fh:
            json.dump({"args": {k: v for k, v in vars(args).items() if k != "kv"}, "summary": summaries, "raw": raws}, fh)


if __name__ == "__main__":
    main()

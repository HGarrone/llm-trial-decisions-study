"""
Prior over the action rules from yes/no answers, by comparing the candidates with each other (the LLM says "yes" too
often, so only the ranking is informative).
"""
import numpy as np

from rule_conjecture import NONE_PRED, NEVER_BACKFIRES, ALWAYS_FULL


def relative_scores(P):
    """Logit of P(yes) minus row and column means, in units of its standard deviation (nan = no question)."""
    P = np.asarray(P, dtype=float)
    Pc = np.clip(P, 0.001, 0.999)
    L = np.log(Pc / (1.0 - Pc))
    row_mean = np.nanmean(L, axis=1, keepdims=True)
    col_mean = np.nanmean(L, axis=0, keepdims=True)
    grand = np.nanmean(L)
    R = L - row_mean - col_mean + grand
    sd = np.nanstd(R)
    if sd < 1e-9:
        return R * 0.0
    return R / sd


def choice_weights(z, beta, p_none):
    """(weights of the candidates, weight of "none") from the scores; beta = trust in the ranking."""
    z = np.asarray(z, dtype=float)
    valid = ~np.isnan(z)
    n = int(valid.sum())
    w = np.zeros_like(z)
    if n > 0:
        w[valid] = (1.0 - p_none) / n * np.exp(beta * z[valid] - beta ** 2 / 2.0)
    total = w.sum() + p_none
    return w / total, p_none / total


def relative_answers(yes, actions, variables, beta=1.5, p_none_pred=9 / 17, p_none_cond=0.5):
    """Answers in the format of rule_conjecture (pred|, needs|, fades| per action) from the P(yes) table."""
    actions = list(actions)
    ids = [a["id"] for a in actions]
    texts = {a["id"]: a["text"] for a in actions}
    idx = {i: k for k, i in enumerate(ids)}
    n = len(ids)
    cols = [(v, l) for v in variables for l in ("low", "high")]
    col_index = {(v, l): j for j, (v, l) in enumerate(cols)}
    pred_mat = np.full((n, n), np.nan)
    needs_mat = np.full((n, len(cols)), np.nan)
    fades_mat = np.full((n, len(cols)), np.nan)
    for key, p in yes.items():
        parts = key.split("|")
        if parts[0] == "pair":
            _, x, y = parts
            if x in idx and y in idx and x != y:
                pred_mat[idx[y], idx[x]] = p
        elif parts[0] == "needs":
            _, y, v, l = parts
            if y in idx and (v, l) in col_index:
                needs_mat[idx[y], col_index[(v, l)]] = p
        elif parts[0] == "fades":
            _, y, v, l = parts
            if y in idx and (v, l) in col_index:
                fades_mat[idx[y], col_index[(v, l)]] = p
    pred_scores = relative_scores(pred_mat)
    needs_scores = relative_scores(needs_mat)
    fades_scores = relative_scores(fades_mat)
    out = {}
    for y in ids:
        ky = idx[y]
        z = pred_scores[ky]
        w, none_w = choice_weights(z, beta, p_none_pred)
        d = {}
        for x in ids:
            if x == y:
                continue
            d[texts[x]] = w[idx[x]]
        d[NONE_PRED] = none_w
        out[f"pred|{y}"] = d
        z = needs_scores[ky]
        w, none_w = choice_weights(z, beta, p_none_cond)
        d = {}
        for j, (v, l) in enumerate(cols):
            d[f"when the partner's {v} is {l}"] = w[j]
        d[NEVER_BACKFIRES] = none_w
        out[f"needs|{y}"] = d
        z = fades_scores[ky]
        w, none_w = choice_weights(z, beta, p_none_cond)
        d = {}
        for j, (v, l) in enumerate(cols):
            d[f"when the partner's {v} is {l}"] = w[j]
        d[ALWAYS_FULL] = none_w
        out[f"fades|{y}"] = d
    return out


def main():
    """Write a prior file for series.py --prior from a v2 probe file."""
    import argparse
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--out", required=True)
    parser.add_argument("--beta", type=float, default=1.5)
    parser.add_argument("--none", choices=("uniform", "rules"), default="uniform",
                        help="weight of the none option: as any other option, or its frequency in the benchmark")
    parser.add_argument("--shuffles", type=int, default=1)
    args = parser.parse_args()
    with open(args.path, "r", encoding="utf8") as f:
        data = json.load(f)
    here = Path(__file__).resolve().parent
    with open(here / "effects_chain.json", "r", encoding="utf8") as f:
        eff = json.load(f)
    V = eff["variables"]
    runs = data["runs"][:args.shuffles]
    keys = runs[0]["yes"].keys()
    yes = {k: float(np.mean([r["yes"][k] for r in runs])) for k in keys}
    p_none = (1 / 17, 1 / 11) if args.none == "uniform" else (9 / 17, 0.5)
    out = {
        "source": args.path,
        "beta": args.beta,
        "none": args.none,
        "shuffles": args.shuffles,
        "runs": [{"answers": relative_answers(yes, eff["actions"], V, args.beta, *p_none)}],
    }
    with open(args.out, "w", encoding="utf8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()

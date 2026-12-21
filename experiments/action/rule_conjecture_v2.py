import argparse
import json
import os
import re
import time

from rule_conjecture import (NONE_PRED, NEVER_BACKFIRES, ALWAYS_FULL, condition_options, shuffled_actions,
                             state_text, guess_from_answers, true_table, score_guess)


def build_yes_no(actions, variables) -> dict:
    """Build all independent yes/no questions (pair, needs, fades)."""
    qs = {}
    for y in actions:
        for x in actions:
            if x["id"] == y["id"]:
                continue
            qid = f"pair|{x['id']}|{y['id']}"
            qs[qid] = {
                "type": "noul",
                "instructions": (f"Consider the action '{y['text']}'. Does doing '{x['text']}' "
                                 f"just before it make it work better than doing it on its own?")
            }
    levels = [(v, l) for v in variables for l in ("low", "high")]
    for y in actions:
        for v, level in levels:
            qs[f"needs|{y['id']}|{v}|{level}"] = {
                "type": "noul",
                "instructions": (f"Does the action '{y['text']}' backfire and make things worse "
                                 f"when the partner's {v} is {level}?")
            }
            qs[f"fades|{y['id']}|{v}|{level}"] = {
                "type": "noul",
                "instructions": (f"Does the action '{y['text']}' have little effect because the partner's "
                                 f"{v} is already {level}?")
            }
    return qs


def ask_yes_no(kv, actions, variables) -> tuple[dict, float]:
    """Ask all yes/no questions once and return {qid: P(yes)} and elapsed milliseconds."""
    questions = build_yes_no(actions, variables)
    t0 = time.perf_counter()
    r = kv.decide(state_text(actions, variables), questions, order="options")
    ms = (time.perf_counter() - t0) * 1000.0
    yes = {qid: float(r.answers[qid].noul) for qid in questions}
    return yes, ms


def to_choice_probs(yes, actions, variables) -> dict:
    """Convert independent P(yes) values into the choice probs format of guess_from_answers."""
    probs = {}
    for y in actions:
        y_id = y["id"]
        # pair question
        w_own = 0.0
        none_weight = 1.0
        weights = {y["text"]: w_own}
        for x in actions:
            if x["id"] == y_id:
                continue
            p = yes[f"pair|{x['id']}|{y_id}"]
            weights[x["text"]] = p
            none_weight *= (1.0 - p)
        weights[NONE_PRED] = none_weight
        total = sum(weights.values())
        if total <= 0.0:
            probs[f"pred|{y_id}"] = {NONE_PRED: 1.0}
        else:
            probs[f"pred|{y_id}"] = {k: v / total for k, v in weights.items()}
        # needs
        weights = {}
        none_weight = 1.0
        for v in variables:
            for level in ("low", "high"):
                p = yes[f"needs|{y_id}|{v}|{level}"]
                weights[f"when the partner's {v} is {level}"] = p
                none_weight *= (1.0 - p)
        weights[NEVER_BACKFIRES] = none_weight
        total = sum(weights.values())
        if total <= 0.0:
            probs[f"needs|{y_id}"] = {NEVER_BACKFIRES: 1.0}
        else:
            probs[f"needs|{y_id}"] = {k: v / total for k, v in weights.items()}
        # fades
        weights = {}
        none_weight = 1.0
        for v in variables:
            for level in ("low", "high"):
                p = yes[f"fades|{y_id}|{v}|{level}"]
                weights[f"when the partner's {v} is {level}"] = p
                none_weight *= (1.0 - p)
        weights[ALWAYS_FULL] = none_weight
        total = sum(weights.values())
        if total <= 0.0:
            probs[f"fades|{y_id}"] = {ALWAYS_FULL: 1.0}
        else:
            probs[f"fades|{y_id}"] = {k: v / total for k, v in weights.items()}
    return probs


def main():
    ap = argparse.ArgumentParser(description="Yes/no version of the chain-world rule probe.")
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--backend", default="llamacpp", choices=("llamacpp", "llamaserver"))
    ap.add_argument("--host", default="http://127.0.0.1:8080")
    ap.add_argument("--answer-prefix", default="")
    ap.add_argument("--resident", type=int, default=7)
    ap.add_argument("--shuffles", default="1,2,3")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tag = re.sub(r"[^A-Za-z0-9]", "_", args.model)
    out = args.out if args.out else f"results/rule_conjecture_v2_{tag}.json"

    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "effects_chain.json"), "r", encoding="utf8") as f:
        eff = json.load(f)
    V = eff["variables"]
    actions = eff["actions"]
    ids = [a["id"] for a in actions]
    truth = true_table(eff)

    from decidekv import KV
    if args.backend == "llamacpp":
        kv = KV(args.model, n_ctx=8192, kv_type="q8_0", resident=args.resident)
    else:
        kv = KV(args.model, backend="llamaserver", host=args.host, answer_prefix=args.answer_prefix)

    runs = []
    for seed in [int(s) for s in args.shuffles.split(",") if s.strip()]:
        acts = shuffled_actions(actions, seed)
        yes, ms = ask_yes_no(kv, acts, V)
        probs = to_choice_probs(yes, acts, V)
        guess = guess_from_answers(probs, acts, V)
        sc = score_guess(guess, truth, ids)
        print(f"shuffle {seed}: {ms/1000:.1f} s  edges F1 {sc['edges']['f1']:.2f} "
              f"(P {sc['edges']['precision']:.2f} R {sc['edges']['recall']:.2f}) "
              f"positions {sc['position_acc']:.2f}  needs {sc['needs_acc']:.2f}  fades {sc['fades_acc']:.2f}",
              flush=True)
        runs.append({"seed": seed, "order": [a["id"] for a in acts], "ms": ms, "yes": yes,
                     "answers": probs, "guess": guess, "score": sc})

    out_path = os.path.join(here, out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    payload = {"model": args.model, "backend": args.backend, "runs": runs,
               "guess": runs[0]["guess"], "truth": truth}
    with open(out_path, "w", encoding="utf8") as f:
        json.dump(payload, f, indent=1)
    print(out_path)


if __name__ == "__main__":
    main()

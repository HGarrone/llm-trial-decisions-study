"""Simulated answerers with a known error rate."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from rule_conjecture import (build_questions, guess_from_answers, score_guess, true_table,
                             NONE_PRED, NEVER_BACKFIRES, ALWAYS_FULL)


def correct_option(qid, effects) -> str:
    """Return the option text a perfect answerer would pick for qid."""
    action_id = qid.split("|", 1)[1]
    actions = {a["id"]: a for a in effects["actions"]}
    if qid.startswith("pred|"):
        target = action_id
        for chain in effects["chains"]:
            if target in chain:
                idx = chain.index(target)
                if idx == 0:
                    return NONE_PRED
                return actions[chain[idx - 1]]["text"]
        return NONE_PRED
    action = actions[action_id]
    if qid.startswith("needs|"):
        needs = action.get("needs")
        if needs is None:
            return NEVER_BACKFIRES
        v, op, th = needs
        return f"when the partner's {v} is {'low' if op == '>=' else 'high'}"
    # fades|
    fades = action.get("fades")
    if fades is None:
        return ALWAYS_FULL
    v, op, th = fades
    return f"when the partner's {v} is {'high' if op == '>=' else 'low'}"


def simulated_answers(effects, error_rate, rng) -> dict:
    """Return probs for all questions, with error_rate fraction of mistakes."""
    actions = effects["actions"]
    variables = effects["variables"]
    questions = build_questions(actions, variables)
    action_text = {a["id"]: a["text"] for a in actions}
    probs = {}
    for qid, q in questions.items():
        options = q["options"]
        correct = correct_option(qid, effects)
        if rng.random() < 1.0 - error_rate:
            picked = correct
        else:
            action_id = qid.split("|", 1)[1]
            candidates = [opt for opt in options if opt != correct]
            if qid.startswith("pred|"):
                own = action_text[action_id]
                candidates = [opt for opt in candidates if opt != own]
            idx = int(rng.integers(len(candidates)))
            picked = candidates[idx]
        other_prob = 0.1 / (len(options) - 1)
        probs[qid] = {opt: (0.9 if opt == picked else other_prob) for opt in options}
    return probs


def make_guesses(effects, error_rate, n, seed) -> tuple:
    """Return (guesses, scores): n guesses with independent simulated answerers."""
    rng = np.random.default_rng([seed, int(round(1000 * error_rate))])
    truth = true_table(effects)
    ids = [a["id"] for a in effects["actions"]]
    guesses = []
    scores = []
    for _ in range(n):
        probs = simulated_answers(effects, error_rate, rng)
        guess = guess_from_answers(probs, effects["actions"], effects["variables"])
        guesses.append(guess)
        scores.append(score_guess(guess, truth, ids))
    return guesses, scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rates", default="0,0.1,0.25,0.5,0.75")
    parser.add_argument("--n", default=12, type=int)
    parser.add_argument("--seed", default=0, type=int)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    with open(here / "effects_chain.json", "r", encoding="utf8") as f:
        effects = json.load(f)
    results_dir = here / "results"
    results_dir.mkdir(exist_ok=True)
    for rate_str in args.rates.split(","):
        rate = float(rate_str)
        guesses, scores = make_guesses(effects, rate, args.n, args.seed)
        out = results_dir / f"corrupt_e{int(round(100 * rate)):02d}.json"
        with open(out, "w", encoding="utf8") as f:
            json.dump({"error_rate": rate, "guesses": guesses, "scores": scores}, f)
        f1s = [s["edges"]["f1"] for s in scores]
        pos = [s["position_acc"] for s in scores]
        needs = [s["needs_acc"] for s in scores]
        fades = [s["fades_acc"] for s in scores]
        print(f"rate={rate:.2f} edges_f1 mean={np.mean(f1s):.3f} "
              f"min={np.min(f1s):.3f} max={np.max(f1s):.3f} "
              f"position_acc={np.mean(pos):.3f} needs_acc={np.mean(needs):.3f} "
              f"fades_acc={np.mean(fades):.3f}")


if __name__ == "__main__":
    main()

"""The LLM guesses, through DecideKV, how every action changes every quality of the partner (a prior for the refutation)."""
import argparse
import json
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LEVELS = (-2.5, -1.0, 0.0, 1.0, 2.5)
WORDS = ("decreases a lot", "decreases a little", "does not change", "increases a little", "increases a lot")

def effect_questions(actions, variables):
    questions = {}
    for a in actions:
        for v in variables:
            questions[f"{a['id']}|{v}"] = {
                "type": "score",
                "instructions": f"Suppose the partner is ready for it. If you {a['text']}, how does the partner's {v} change?",
                "criteria": [f"the {v} {w}" for w in WORDS],
            }
    return questions

def guess_effects(kv, context, actions, variables):
    t0 = time.time()
    r = kv.decide(context, effect_questions(actions, variables), order="options")
    ms = (time.time() - t0) * 1000.0
    M = {}
    for a in actions:
        aid = a["id"]
        vals = []
        for v in variables:
            probs = r.answers[f"{aid}|{v}"].probabilities
            s = 0.0
            for level, p in probs.items():
                s += LEVELS[int(level)] * float(p)
            vals.append(s)
        M[aid] = vals
    return M, ms

def sign_report(M, actions, threshold=0.3):
    n_effects = right = opposite = missed = n_zero = false_alarm = 0
    for a in actions:
        aid = a["id"]
        true = a["a"]
        guess = M[aid]
        for t_true, g in zip(true, guess):
            t = (t_true > threshold) - (t_true < -threshold)
            g = (g > threshold) - (g < -threshold)
            if t != 0:
                n_effects += 1
                if g == t:
                    right += 1
                elif g == -t:
                    opposite += 1
                else:
                    missed += 1
            else:
                n_zero += 1
                if g != 0:
                    false_alarm += 1
    return {"n_effects": n_effects, "right": right, "opposite": opposite,
            "missed": missed, "n_zero": n_zero, "false_alarm": false_alarm}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--effects", default="effects_sense.json")
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(os.path.join(HERE, args.effects), "r", encoding="utf8") as f:
        eff = json.load(f)
    from decidekv import KV
    kv = KV(args.model, n_ctx=8192, kv_type="q8_0", resident=7)
    context = eff["context"] + " The partner has these qualities, each from 0 to 10: " + ", ".join(eff["variables"]) + "."
    guess_effects(kv, context, eff["actions"][:2], eff["variables"])
    M, ms = guess_effects(kv, context, eff["actions"], eff["variables"])
    report = sign_report(M, eff["actions"])
    out = {"model": args.model, "ms": ms, "effects": M, "report": report}
    with open(args.out, "w", encoding="utf8") as f:
        json.dump(out, f, indent=1)
    print(report)
    print(ms)

if __name__ == "__main__":
    main()

"""Batch 4 analysis: 27B against 8B and the classical references, hybrids against the references, on the same
partners (paired), with times. Usage: python analyze_batch4.py > results/batch4_analysis.txt"""
import json
import os

from run import paired, stat, time_stat

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def load(name, tag=""):
    """raw runs of every policy of a results file, keys suffixed with tag; None if the file is missing."""
    path = os.path.join(R, name)
    if not os.path.exists(path):
        return None
    d = json.load(open(path))
    return {k + tag: v for k, v in d["raw"].items()}


def cut(runs, n):
    """The first n partners of every run."""
    return [r[:n] for r in runs]


def table(title, raw, names, refs, n, curve=False):
    sel = list(range(n))
    print(f"\n## {title} ({n} partners)\n")
    head = "| policy | success % | cold % | wrong/step | ms/decision |"
    if curve:
        head += " ep1 | ep2 | ep3 | ep4 |"
    print(head)
    print("|" + "---|" * (head.count("|") - 1))
    for k in names + refs:
        if k not in raw:
            continue
        runs = cut(raw[k], n)
        s, c, w, t = stat(runs, "success", sel), stat(runs, "cold", sel), stat(runs, "wrong_rate", sel), \
            time_stat(runs, sel)
        row = (f"| {k} | {100 * s['value']:.1f} ± {100 * s['U']:.1f} | {100 * c['value']:.1f} ± {100 * c['U']:.1f} "
               f"| {w['value']:.2f} | {t['value']:.1f} ± {t['U']:.1f} |")
        if curve:
            row += "".join(f" {100 * stat(runs, f'ep{e}', sel)['value']:.0f} |" for e in range(len(runs[0][0])))
        print(row)
    print("\nPaired differences (success, points, ± U k=2, sign-flip p):\n")
    for k in names:
        if k not in raw:
            continue
        for ref in refs:
            if ref not in raw or ref == k:
                continue
            a, b = cut(raw[k], n), cut(raw[ref], n)
            ps, pc = paired(a, b, "success", sel), paired(a, b, "cold", sel)
            print(f"- {k} − {ref}: success {100 * ps['diff']:+.1f} ± {100 * ps['U']:.1f} (p={ps['p_signflip']:.4f}); "
                  f"cold {100 * pc['diff']:+.1f} ± {100 * pc['U']:.1f} (p={pc['p_signflip']:.4f})")


def main():
    raw = {}
    for f, tag in [("order_partner1.json", ""), ("fair_long_llm.json", ""), ("fair27_conj_long.json", "@27B"),
                   ("hybrid8_long.json", "")]:
        raw.update(load(f, tag) or {})
    table("Long term (4 episodes, K=0): 27B conjecture", raw,
          ["conjecture-optimistic@27B", "conjecture-ucb@27B"],
          ["conjecture-optimistic", "conjecture-ucb", "linucb", "forecast-optimistic", "forecast"], 60, True)
    for K in (0, 4):
        rk = {}
        for f, tag in [(f"fair_k{K}_nl.json", ""), (f"fair_k{K}_llm.json", ""), (f"fair27_k{K}_llm.json", "@27B")]:
            rk.update(load(f, tag) or {})
        table(f"First episode, K={K} demonstrations: 27B LLM policies", rk,
              ["llm-zero@27B", "llm-fewshot@27B", "llm-digest@27B"],
              ["llm-zero", "llm-fewshot", "llm-digest", "linucb", "forecast-optimistic"], 60)
    table("Long term (4 episodes, K=0): hybrids, Qwen3-8B", raw,
          ["hybrid-explore", "hybrid-shortlist", "hybrid-optimistic-digest"],
          ["linucb", "forecast-optimistic", "llm-digest", "llm-zero"], 120, True)


if __name__ == "__main__":
    main()

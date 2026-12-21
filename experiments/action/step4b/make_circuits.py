"""DecideKV's circuits: for every action b, its best causes a (cause table) and, for each, what must come before a then b.
python make_circuits.py FIRST N -> results/circ_FIRST.json: {series: {b: [[c, a], ...]}} in order of proposal"""
import json, sys, time
import numpy as np
from decidekv import KV
from world import load_effects, permutation
first, n = int(sys.argv[1]), int(sys.argv[2]); eff = load_effects("effects_sense.json"); A = eff["actions"]; K = len(A)
tx = {a["id"]: a["text"] for a in A}; inv = {v: k for k, v in tx.items()}; cause = json.load(open(f"results/cause_{first}.json"))["causes"]
kv = KV("qwen3:8b", n_ctx=8192, kv_type="q8_0", resident=7); out = {}; ms = []
for s in range(first, first + n):
    texts = [A[k]["text"] for k in permutation(K, "partner1", s)]; out[s] = {}
    idx = kv.index(texts, task="You are learning how to deal with a partner by trial. " + eff["context"],
                   question="Which action should be done first, so that the other two work?", noun="action", state_label="Situation")
    idx.choose("warm-up")
    for b in tx:
        got = {}
        for a in cause[str(s)][b][:2]:
            o = []
            for r in range(3):
                t0 = time.perf_counter()
                o.append(idx.choose(f'You want to do two actions, one right after the other: first "{tx[a]}", then "{tx[b]}". Done alone they had '
                                    f'no good effect: one more action must come before them, as a preparation.', exclude=[tx[a], tx[b]] + o).choice)
                if r == 0: ms.append(1000 * (time.perf_counter() - t0))
            got[a] = [inv[x] for x in o]
        aa = cause[str(s)][b][:2]
        out[s][b] = [[got[a][r], a] for r in range(3) for a in aa]
json.dump({"circuits": out, "ms": ms}, open(f"results/circ_{first}.json", "w"))
for c in eff["chains"]:
    if len(c) == 3:
        r = [out[s][c[2]].index(c[:2]) + 1 if c[:2] in out[s][c[2]] else 99 for s in out]
        print(c, "position of the true circuit:", {q: r.count(q) for q in sorted(set(r))})
print("ms", np.median(ms).round(0)); print(out[first]["guide_hand"], out[first]["groom"])

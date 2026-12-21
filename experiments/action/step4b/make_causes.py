"""DecideKV's 6 best causes of every action, for the shown order of every series. python make_causes.py FIRST N"""
import json, sys, time
import numpy as np
from decidekv import KV
from world import load_effects, permutation
first, n = int(sys.argv[1]), int(sys.argv[2]); eff = load_effects("effects_sense.json"); A = eff["actions"]; K = len(A)
inv = {a["text"]: a["id"] for a in A}; kv = KV("qwen3:8b", n_ctx=8192, kv_type="q8_0", resident=7); out = {}; ms = []
for s in range(first, first + n):
    texts = [A[k]["text"] for k in permutation(K, "partner1", s)]; out[s] = {}
    idx = kv.index(texts, task="You are learning how to deal with a partner by trial. " + eff["context"],
                   question="Which action should be done immediately before it, so that it works?", noun="action", state_label="Situation")
    idx.choose("warm-up")
    for b in texts:
        o = []
        for r in range(6):
            t0 = time.perf_counter()
            o.append(idx.choose(f'You tried this action on its own several times: "{b}". It had no good effect: something must come first, '
                                f'as a preparation for it.', exclude=[b] + o).choice)
            if r == 0: ms.append(1000 * (time.perf_counter() - t0))
        out[s][inv[b]] = [inv[x] for x in o]
json.dump({"causes": out, "ms": ms}, open(f"results/cause_{first}.json", "w"))
tr = {c[i]: c[i-1] for c in eff["chains"] for i in range(1, len(c))}
for b, a in tr.items():
    r = [out[s][b].index(a) + 1 if a in out[s][b] else 99 for s in out]; print(b, "<-", a, "first", sum(x == 1 for x in r), "within 3", sum(x <= 3 for x in r), "within 6", sum(x <= 6 for x in r), "of", len(r))
print("ms median", np.median(ms).round(0))

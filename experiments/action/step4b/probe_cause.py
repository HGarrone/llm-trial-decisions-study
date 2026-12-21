"""Does DecideKV find the action that must come right before b? Top-1 and top-3 on the 8 true links, over several shown orders."""
import json, sys, time
import numpy as np
from decidekv import KV
from world import load_effects, permutation
model = sys.argv[1]; res = int(sys.argv[2]); eff = load_effects("effects_sense.json"); A = eff["actions"]; K = len(A)
true = {c[i]: c[i-1] for c in eff["chains"] for i in range(1, len(c))}; tx = {a["id"]: a["text"] for a in A}; inv = {v: k for k, v in tx.items()}
kv = KV(model, n_ctx=8192, kv_type="q8_0", resident=res); out = []
for seed in range(200, 206):
    texts = [A[k]["text"] for k in permutation(K, "partner1", seed)]
    idx = kv.index(texts, task="You are learning how to deal with a partner by trial. " + eff["context"],
                   question="Which action should be done immediately before it, so that it works?", noun="action", state_label="Situation")
    idx.choose("warm-up")
    for b, a in true.items():
        t0 = time.perf_counter(); ex = [tx[b]]; order = []
        for r in range(3):
            c = idx.choose(f'You tried this action on its own several times: "{tx[b]}". It had no good effect: something must come first, '
                           f'as a preparation for it.', exclude=ex + [tx[o] for o in order]).choice; order.append(inv[c])
            if r == 0: ms = 1000 * (time.perf_counter() - t0)
        out.append((b, a, order, ms))
for b, a in true.items():
    o = [x for x in out if x[0] == b]; print(f"{b:11s} <- {a:13s} top1 {sum(x[2][0]==a for x in o)}/6 top3 {sum(a in x[2] for x in o)}/6  answers {[x[2][0] for x in o]}")
print("top1", np.mean([x[2][0]==x[1] for x in out]).round(2), "top3", np.mean([x[1] in x[2] for x in out]).round(2), "chance", round(1/18, 2), round(3/18, 2), "ms", np.median([x[3] for x in out]).round(0))

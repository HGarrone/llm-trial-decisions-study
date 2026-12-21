"""One guess of the rules by Qwen4, one question per task (3 answers, in 3 shown orders). python guess_qwen4.py WORLD.json OUT SEED0
OUT.json: runs[0].answers in the format of rule_conjecture (preparation, harmful when, weak when), pairs = priority of every pair, effects."""
import json, re, sys, time, urllib.request
import numpy as np
from world import load_effects
from rule_conjecture import NONE_PRED, NEVER_BACKFIRES, ALWAYS_FULL
world, outp, seed0 = sys.argv[1], sys.argv[2], int(sys.argv[3]); eff = load_effects(world); A = eff["actions"]; K = len(A); V = eff["variables"]
ctx = eff.get("context") or json.load(open("effects_sense.json"))["context"].split(" Around you")[0]
ids = [a["id"] for a in A]; tx = {a["id"]: a["text"] for a in A}; n = 3; ans = {}; pairs = {}; E = np.zeros((K, 5)); ms = []; got = 0; r = 0
pred = {b: {} for b in ids}; cond = {"harmful_when": {b: {} for b in ids}, "weak_when": {b: {} for b in ids}}
while got < n and r < 9:
    o = np.random.default_rng(seed0 * 100 + r).permutation(K); r += 1
    q = ctx + "\n\nActions:\n" + "\n".join(f"{i+1}. {A[k]['text']}" for i, k in enumerate(o)) + f"""

Every action changes the partner's {', '.join(V)} (each on a scale 0-10). Use the context and common sense.
1. "sequences": some actions work only if another action was done immediately before them; a sequence can be two or three actions long; many actions work on their own. Give the sequences that make sense here.
2. "harmful_when": only the actions that do the opposite of what they should when one quality is low or high. Leave out the actions for which you are not confident.
3. "weak_when": only the actions that have little effect when one quality is already low or high. Leave out the others.
4. "effects": for every action, the change of [{', '.join(V)}] when it works, each from -3 to 3.
Answer only with JSON, using the action numbers: {{"sequences": [[1, 2, 3], [4, 5]], "harmful_when": {{"6": ["trust", "low"]}}, "weak_when": {{"7": ["hunger", "low"]}}, "effects": {{"1": [0, 1, 0, 0, 0]}}}}"""
    t0 = time.time()
    a = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps({"model": "qwen4",
        "max_tokens": 14000, "seed": seed0 * 100 + r, "messages": [{"role": "user", "content": q}]}).encode(), {"Content-Type": "application/json"}), timeout=500))
    ms.append(time.time() - t0)
    try:
        t = a["choices"][0]["message"]["content"]; j = json.loads(re.search(r"\{.*\}", t, re.S).group(0)); name = lambda x: ids[o[int(x) - 1]]
        sq = [[name(x) for x in c] for c in j["sequences"]]; P = {}
        e = np.zeros((K, 5))
        for k, v in j["effects"].items(): e[ids.index(name(k))] = v
        cs = {c: {name(k): (v[0], v[1]) for k, v in j[c].items()} for c in cond}; assert all(v in V and l in ("low", "high") for c in cs.values() for v, l in c.values())
    except Exception as x: print("unreadable", repr(x)[:100]); continue
    got += 1; E += e / n
    for c in sq:
        for x in c:
            for y in c:
                if x != y: P[f"{x}>{y}"] = max(P.get(f"{x}>{y}", 0), 0.5)
        for i in range(1, len(c)): P[f"{c[i-1]}>{c[i]}"] = 1.0
    for k, v in P.items(): pairs[k] = pairs.get(k, 0) + v / n
    for b in ids:
        c = [tx[s[s.index(b) - 1]] for s in sq if b in s and s.index(b) > 0] or [NONE_PRED]
        for x in c: pred[b][x] = pred[b].get(x, 0) + 1 / n / len(c)
        for w, none in (("harmful_when", NEVER_BACKFIRES), ("weak_when", ALWAYS_FULL)):
            x = f"when the partner's {cs[w][b][0]} is {cs[w][b][1]}" if b in cs[w] else none
            cond[w][b][x] = cond[w][b].get(x, 0) + 1 / n
for b in ids: ans["pred|" + b], ans["needs|" + b], ans["fades|" + b] = pred[b], cond["harmful_when"][b], cond["weak_when"][b]
json.dump({"runs": [{"answers": ans}], "pairs": pairs, "effects": dict(zip(ids, E.tolist())), "s": ms}, open(f"results/{outp}.json", "w"))
T = [(c[i-1], c[i]) for c in eff["chains"] for i in range(1, len(c))]; true = np.array([a["a"] for a in A])
print(outp, f"answers {got}, {np.median(ms):.0f} s each; true pairs with some priority {sum(pairs.get(f'{a}>{b}',0)>0 for a,b in T)}/{len(T)}, pairs with priority {len(pairs)} of {K*(K-1)};",
      "P(harmful condition) mean", round(1 - np.mean([ans['needs|'+b].get(NEVER_BACKFIRES, 0) for b in ids]), 2), "| lever", {f"{a}>{b}": round(pairs.get(f"{a}>{b}", 0), 2) for a, b in T},
      "| effects correlation", round(float(np.corrcoef(E.ravel(), true.ravel())[0, 1]), 2))

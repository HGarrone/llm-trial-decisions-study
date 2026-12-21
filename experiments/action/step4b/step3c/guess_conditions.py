"""Qwen4's first guess of the conditions between actions: who produces them, who needs them. python guess_conditions.py WORLD OUT SEED0"""
import json, re, sys, time, urllib.request
import numpy as np
from world import load_effects
world, outp, seed0 = sys.argv[1], sys.argv[2], int(sys.argv[3]); eff = load_effects(world); A = eff["actions"]; K = len(A); V = eff["variables"]
ctx = eff.get("context") or json.load(open("effects_sense.json"))["context"].split(" Around you")[0]; ids = [a["id"] for a in A]; out = []; ms = []; r = 0
while len(out) < 3 and r < 9:
    o = np.random.default_rng(seed0 * 100 + r).permutation(K); r += 1
    q = ctx + "\n\nActions:\n" + "\n".join(f"{i+1}. {A[k]['text']}" for i, k in enumerate(o)) + """

Some actions work only if the partner is in the right condition, for example "it is watching you" or "it has seen how the object works". Other actions bring the partner into that condition. Different actions can produce the same condition, and an action can need two conditions at once. Many actions need nothing.
Use the context and common sense and list the conditions that matter here. For each one give a short name, the actions that produce it and the actions that need it.
Answer only with JSON, using the action numbers: {"conditions": [{"name": "...", "produced_by": [1, 2], "needed_by": [3]}]}"""
    t0 = time.time()
    a = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps({"model": "qwen4", "max_tokens": 14000,
        "seed": seed0 * 100 + r, "messages": [{"role": "user", "content": q}]}).encode(), {"Content-Type": "application/json"}), timeout=500)); ms.append(time.time() - t0)
    try:
        j = json.loads(re.search(r"\{.*\}", a["choices"][0]["message"]["content"], re.S).group(0)); f = lambda l: sorted({ids[o[int(x) - 1]] for x in l})
        out.append([{"name": c["name"], "from": f(c["produced_by"]), "to": f(c["needed_by"])} for c in j["conditions"]])
    except Exception as x: print("unreadable", repr(x)[:100])
json.dump({"guesses": out, "s": ms}, open(f"results/{outp}.json", "w")); print(outp, f"{np.median(ms):.0f} s")
L = {(a, b) for g in out for c in g for a in c["from"] for b in c["to"] if a != b}
T = {(a, b) for b, cs in eff["requires"].items() for c in cs for a in eff["conditions"][c]["from"]} if "requires" in eff else {(c[i-1], c[i]) for c in eff["chains"] for i in range(1, len(c))}
print("links proposed", len(L), "true", len(L & T), "of", len(T)); [print("  ", c["name"], c["from"], "->", c["to"]) for c in out[0]]

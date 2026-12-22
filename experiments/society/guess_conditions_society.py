"""Qwen4's first guess of the conditions between the PAI-Society macro-actions (same prompt as
../action/step4b/step3c/guess_conditions.py). python guess_conditions_society.py OUT SEED0 -> results/OUT.json"""
import json, os, re, sys, time, urllib.request
import numpy as np
from society_adapter import MACROS
CONTEXT = ("You are Ada, a child in a room drawn as a grid, and you play with a partner, Bruno. A prize lies behind "
           "a closed door or in a niche closed by a boulder. The door opens only when two levers, far apart, are held "
           "in the same turn: one by you and one by the partner. A heavy boulder moves only if both of you push it in "
           "the same direction in the same turn; a light boulder you can push alone, and a boulder may block the way "
           "to a lever. Bruno is cooperative: he goes by himself to a lever or to the boulder and waits there. You "
           "choose one action at a time; an action may take several turns. What you see, each on a scale 0-10: "
           "distance to the prize (steps to a prize you can reach, 10 if none can be reached, 0 once it is taken); "
           "distance to the tool (steps to the nearest lever or boulder); me at the tool (10 when you stand on a "
           "lever or next to a boulder, else 0); partner at the tool (the same for Bruno); prize taken (10 once "
           "the prize has been taken, else 0). The goal: prize taken.")
outp, seed0 = sys.argv[1], int(sys.argv[2]); A = [{"id": i, "text": t} for i, t in MACROS]; K = len(A)
ctx = CONTEXT; ids = [a["id"] for a in A]; out = []; ms = []; r = 0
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
print("first guess:"); [print("  ", c["name"], c["from"], "->", c["to"]) for c in out[0]]

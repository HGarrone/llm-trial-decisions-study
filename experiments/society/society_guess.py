"""Qwen4's guess of the rules of the PAI-Society macro-actions (3 answers in 3 shown orders).
python society_guess.py OUT SEED0  ->  results/OUT.json"""
import json, re, os, sys, time, urllib.request
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "action"))
from rule_conjecture import NONE_PRED, NEVER_BACKFIRES, ALWAYS_FULL
from society_adapter import MACROS, VARIABLES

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

outp, seed0 = sys.argv[1], int(sys.argv[2])
A = [{"id": i, "text": t} for i, t in MACROS]; K = len(A); V = VARIABLES
ctx = CONTEXT
ids = [a["id"] for a in A]; tx = {a["id"]: a["text"] for a in A}; n = 3; ans = {}; pairs = {}; E = np.zeros((K, 5)); ms = []; got = 0; r = 0
pred = {b: {} for b in ids}; cond = {"harmful_when": {b: {} for b in ids}, "weak_when": {b: {} for b in ids}}
while got < n and r < 9:
    o = np.random.default_rng(seed0 * 100 + r).permutation(K); r += 1
    q = ctx + "\n\nActions:\n" + "\n".join(f"{i+1}. {A[k]['text']}" for i, k in enumerate(o)) + f"""

Every action changes the quantities {', '.join(V)} (each on a scale 0-10). Use the context and common sense.
1. "sequences": some actions work only if another action was done immediately before them; a sequence can be two or three actions long; many actions work on their own. Give the sequences that make sense here.
2. "harmful_when": only the actions that do the opposite of what they should when one quantity is low or high. Leave out the actions for which you are not confident.
3. "weak_when": only the actions that have little effect when one quantity is already low or high. Leave out the others.
4. "effects": for every action, the change of [{', '.join(V)}] when it works, each from -3 to 3.
Answer only with JSON, using the action numbers: {{"sequences": [[1, 2, 3], [4, 5]], "harmful_when": {{"6": ["me at the tool", "low"]}}, "weak_when": {{"7": ["prize taken", "low"]}}, "effects": {{"1": [0, 1, 0, 0, 0]}}}}"""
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
os.makedirs("results", exist_ok=True)
json.dump({"runs": [{"answers": ans}], "pairs": pairs, "effects": dict(zip(ids, E.tolist())), "s": ms}, open(f"results/{outp}.json", "w"))
print(outp, f"answers {got}, {np.median(ms):.0f} s each, pairs with priority {len(pairs)}",
      {k: round(v, 2) for k, v in sorted(pairs.items(), key=lambda x: -x[1])[:8]})
"""One question per task to Qwen4: which sequences and which conditions make sense? 8 shown orders; compared with the true rules."""
import json, re, time, urllib.request
import numpy as np
from world import load_effects, permutation
eff = load_effects("effects_sense.json"); A = eff["actions"]; K = len(A); out = []
true = [(c[i-1], c[i]) for c in eff["chains"] for i in range(1, len(c))]
for s in range(200, 208):
    P = permutation(K, "partner1", s); ids = [A[k]["id"] for k in P]
    q = eff["context"] + "\n\nActions:\n" + "\n".join(f"{i+1}. {A[k]['text']}" for i, k in enumerate(P)) + (
        "\n\nSome actions work only if another action was done immediately before them; sequences can be two or three actions long. Many actions "
        "work on their own. Propose the sequences that make sense here. Also say which actions would cause harm in some state of the partner "
        "(its hunger, trust, calm, attention or cooperation being low or high); list only those you are confident about.\nAnswer only with JSON: "
        '{"sequences": [[first, second, third], [first, second]], "harmful_when": {"action number": "condition"}} using the action numbers.')
    t0 = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps({"model": "qwen4", "max_tokens": 12000, "seed": s,
        "messages": [{"role": "user", "content": q}]}).encode(), {"Content-Type": "application/json"}), timeout=400))
    t = r["choices"][0]["message"]["content"]; m = re.search(r"\{.*\}", t, re.S)
    try: j = json.loads(m.group(0))
    except Exception: print(s, "unreadable", t[:200]); out.append(None); continue
    sq = [[ids[int(x)-1] for x in c] for c in j["sequences"]]; L = {(c[i-1], c[i]) for c in sq for i in range(1, len(c))}
    out.append((L, sq, len(j.get("harmful_when", {})))); print(s, f"{time.time()-t0:.0f} s, true links {len(L & set(true))}/8, false {len(L-set(true))}, harmful conditions {len(j.get('harmful_when', {}))}", sq, flush=True)
g = [o for o in out if o]
for t in true: print(t, sum(t in o[0] for o in g), "of", len(g))

"""Probe: what rules does an LLM write with no context, with context, with the rules told in words?
Usage: context_probe.py ollama:<model>|llama  out.json   then   context_probe.py prior out.json context|told prior.json
(the second form turns the answers, as votes over the shuffles, into a prior file for series.py --prior)."""
import json
import os
import random
import sys
import time
import urllib.request
E = os.path.dirname(os.path.abspath(__file__)) + "/"
eff = json.load(open(E + os.environ.get("EFFECTS", "effects_chain.json"), encoding="utf8")); A = eff["actions"]; V = eff["variables"]
CONDS = [f"{v} {l}" for v in V for l in ("low", "high")]
BASE = ("You are getting to know a partner and want to change how it feels and behaves. The partner has five qualities, "
        "each from 0 to 10: " + ", ".join(V) + ".")
CONTEXT = ("You are the caretaker, and you are doing this right now. You have just met this partner: it is hungry, it does "
           "not trust strangers yet, it is easily distracted and it does not want to cooperate. In the room there is a "
           "lever it has never used, some food and an object to play with. You have 16 moves, and three bad moves end the "
           "meeting. What you may be asked to reach: " + "; ".join(g["text"] for g in eff["goals"]) + ". The partner has "
           "five qualities, each from 0 to 10: " + ", ".join(V) + ".")
STORY = ("What you know about this partner: it watches what your hands do only if you have just caught its eye. It lets "
         "its hand be led to the lever only right after it has seen you use the lever, and if its attention is low being "
         "touched frightens it. It takes food from a hand only when that person has just settled next to it, and it does "
         "not care about treats when it is not hungry. It lets itself be groomed only right after it has accepted a treat, "
         "and never when it is agitated. It looks at an object only after hearing its name; it plays only with an object "
         "it has just been shown, and games upset it when it is agitated. When it is already very attentive, objects and "
         "games add little. Gestures seem a threat unless your voice has just become low, and they add little when it is "
         "already calm. It follows you to a quiet corner only right after a calming gesture, and if it does not trust you "
         "it feels trapped there. Once it cooperates, seeing the lever used again teaches it little.")
if "context" in eff:          # worlds that carry their own text: context, and the reason of every rule told in words
    CONTEXT = (eff["context"] + " You have 16 moves, and three bad moves end the meeting. What you may be asked to reach: "
               + "; ".join(g["text"] for g in eff["goals"]) + ". The partner has five qualities, each from 0 to 10: "
               + ", ".join(V) + ".")
    STORY = "What is known about each action: " + " ".join(f"{a['text']}: {a['why']}" for a in A)
TASK = ("\n\nThe actions you can do:\n{acts}\n\nSome actions work only right after another action that prepares them (up to three "
        "steps in a row); others need no preparation. Some harm when one quality is low or high; some have little effect when "
        "one quality is low or high. First write the routines you would follow, each as actions in order. Then, for every "
        "action, give: prepared_by (the action that must come just before it, or none), harms_when and weak_when (a condition, "
        "or none).")
ids = [a["id"] for a in A]
def schema():
    act = {"type": "object", "properties": {"prepared_by": {"type": "string", "enum": ids + ["none"]},
           "harms_when": {"type": "string", "enum": ["none"] + CONDS}, "weak_when": {"type": "string", "enum": ["none"] + CONDS}},
           "required": ["prepared_by", "harms_when", "weak_when"]}
    return {"type": "object", "properties": {
        "routines": {"type": "array", "maxItems": 8, "items": {"type": "array", "maxItems": 6, "items": {"type": "string", "enum": ids}}},
        "rules": {"type": "object", "properties": {i: act for i in ids}, "required": ids}}, "required": ["routines", "rules"]}
def post(url, body):
    r = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=900))
def ask(engine, prompt):
    if engine == "llama":
        o = post("http://127.0.0.1:8080/v1/chat/completions", {"messages": [{"role": "user", "content": prompt}], "max_tokens": 6000,
                 "temperature": 0.3, "chat_template_kwargs": {"reasoning_effort": 0.2},
                 "response_format": {"type": "json_schema", "json_schema": {"name": "r", "schema": schema()}}})
        return json.loads(o["choices"][0]["message"]["content"])
    o = post("http://127.0.0.1:11434/api/chat", {"model": engine.split(":", 1)[1], "messages": [{"role": "user", "content": prompt}],
             "stream": False, "think": False, "format": schema(), "options": {"temperature": 0.3, "num_ctx": 8192, "num_predict": 4000}})
    return json.loads(o["message"]["content"])
pred = {c[i + 1]: c[i] for c in eff["chains"] for i in range(len(c) - 1)}
def true_cond(a, key):
    if key not in a: return "none"
    v, op, _ = a[key]; low = (op == ">=") if key == "needs" else (op == "<=")
    return f"{v} {'low' if low else 'high'}"
def score(r):
    r = r["rules"]; hit = sum(r[y]["prepared_by"] == x for y, x in pred.items()); said = sum(v["prepared_by"] != "none" for v in r.values())
    f = lambda k, q: (sum(true_cond(a, k) != "none" and r[a["id"]][q] == true_cond(a, k) for a in A),
                      sum(r[a["id"]][q] != "none" for a in A))
    return {"links_right": hit, "links_said": said, "harm": f("needs", "harms_when"), "weak": f("fades", "weak_when")}
def votes(res, cond):
    """Share of the shuffles that gave each answer, in the format of rule_conjecture."""
    from rule_conjecture import NONE_PRED, NEVER_BACKFIRES, ALWAYS_FULL
    texts = {a["id"]: a["text"] for a in A}; out = {}
    runs = [r["answer"]["rules"] for r in res if r["cond"] == cond and r["answer"]]
    for i in ids:
        for key, q, none in (("pred", "prepared_by", NONE_PRED), ("needs", "harms_when", NEVER_BACKFIRES),
                             ("fades", "weak_when", ALWAYS_FULL)):
            d = {}
            for r in runs:
                v = r[i][q]
                text = none if v == "none" else texts[v] if key == "pred" else "when the partner's %s is %s" % tuple(v.split())
                d[text] = d.get(text, 0) + 1 / len(runs)
            out[f"{key}|{i}"] = d
    return out
if __name__ == "__main__":
    if sys.argv[1] == "prior":
        answers = votes(json.load(open(sys.argv[2], encoding="utf8")), sys.argv[3])
        json.dump({"runs": [{"answers": answers}]}, open(sys.argv[4], "w", encoding="utf8"))
        sys.exit()
    engine, out = sys.argv[1], sys.argv[2]; res = []
    for name, head in (("dark", BASE), ("context", CONTEXT), ("told", CONTEXT + " " + STORY)):
        if name not in os.environ.get("CONDS", "dark,context,told"):
            continue
        for seed in json.loads(os.environ.get("SEEDS", "[1, 2, 3]")):
            acts = A[:]; random.Random(seed).shuffle(acts)
            t = time.time()
            try:
                r = ask(engine, head + TASK.format(acts="\n".join(f"- {a['id']}: {a['text']}" for a in acts)))
                s = score(r)
            except Exception as ex:
                r, s = None, {"error": repr(ex)[:200]}
            s["s"] = round(time.time() - t, 1); res.append({"cond": name, "seed": seed, "score": s, "answer": r})
            print(name, seed, s, flush=True)
            json.dump(res, open(out, "w", encoding="utf8"), indent=1)

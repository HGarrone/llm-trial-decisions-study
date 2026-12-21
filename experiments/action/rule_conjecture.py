import argparse
import json
import os
import re
import time

import numpy as np

NONE_PRED = "nothing in particular: it works on its own"
NEVER_BACKFIRES = "it never backfires"
ALWAYS_FULL = "it always has its full effect"
LOW, HIGH = 4.0, 6.0


def condition_options(variables) -> list:
    """One option per variable per level: low then high."""
    return [f"when the partner's {v} is {level}" for v in variables for level in ("low", "high")]


def shuffled_actions(actions, seed) -> list:
    """Actions in a random order; seed 0 keeps the original order."""
    if seed == 0:
        return list(actions)
    idx = np.random.default_rng(seed).permutation(len(actions))
    return [actions[i] for i in idx]


def state_text(actions, variables) -> str:
    """The grounding text shown to the model."""
    return ("You are getting to know a partner and want to change how it feels and behaves. "
            "The partner has five qualities, each from 0 to 10: " + ", ".join(variables) + ". "
            "You can do these actions: " + "; ".join(a["text"] for a in actions) + ".")


def build_questions(actions, variables) -> dict:
    """Three Choice questions per action, sharing option lists."""
    pred_opts = [b["text"] for b in actions] + [NONE_PRED]
    cond = condition_options(variables)
    needs_opts = cond + [NEVER_BACKFIRES]
    fades_opts = cond + [ALWAYS_FULL]
    qs = {}
    for a in actions:
        qs[f"pred|{a['id']}"] = {
            "type": "choice",
            "instructions": (f"Consider the action '{a['text']}'. Which action, done just before it, "
                             "makes it work well?"),
            "options": pred_opts,
        }
        qs[f"needs|{a['id']}"] = {
            "type": "choice",
            "instructions": (f"Consider the action '{a['text']}'. When does it backfire and make things "
                             "worse?"),
            "options": needs_opts,
        }
        qs[f"fades|{a['id']}"] = {
            "type": "choice",
            "instructions": (f"Consider the action '{a['text']}'. When does it have little effect, "
                             "because the partner is already in that state?"),
            "options": fades_opts,
        }
    return qs


def ask(kv, actions, variables) -> tuple:
    """One timed decide call; returns (probabilities, milliseconds)."""
    t0 = time.perf_counter()
    r = kv.decide(state_text(actions, variables), build_questions(actions, variables),
                  full=True, order="options")
    ms = (time.perf_counter() - t0) * 1000.0
    probs = {}
    for qid, ans in r.answers.items():
        probs[qid] = dict(ans.probabilities)
    return probs, ms


def _cycle_nodes(pred):
    """Return the nodes in the first cycle found following pred, or None."""
    for start in list(pred):
        seen = {}
        path = []
        node = start
        while node is not None:
            if node in seen:
                return path[seen[node]:]
            seen[node] = len(path)
            path.append(node)
            node = pred[node][0] if node in pred else None
    return None


def guess_from_answers(probs, actions, variables) -> dict:
    """Turn option probabilities into a guessed rule table."""
    text_to_id = {a["text"]: a["id"] for a in actions}
    texts = {a["text"] for a in actions}

    pred = {}
    for a in actions:
        qid = f"pred|{a['id']}"
        best, best_p = None, -1.0
        for opt, p in probs.get(qid, {}).items():
            if opt == a["text"]:
                continue
            if p > best_p:
                best, best_p = opt, p
        if best is None or best == NONE_PRED:
            continue
        pid = text_to_id.get(best)
        if pid is None:
            continue
        pred[a["id"]] = (pid, best_p)

    # 1. cut cycles
    while True:
        cyc = _cycle_nodes(pred)
        if cyc is None:
            break
        min_node, min_p = None, None
        for node in cyc:
            p = pred[node][1]
            if min_p is None or p < min_p:
                min_node, min_p = node, p
        del pred[min_node]

    # 2. one child per parent
    by_parent = {}
    for child, (parent, p) in pred.items():
        by_parent.setdefault(parent, []).append((child, p))
    for parent, children in by_parent.items():
        if len(children) <= 1:
            continue
        keep = max(children, key=lambda t: t[1])[0]
        for child, p in children:
            if child != keep:
                del pred[child]

    # 3. at most 3 steps
    def depth(node, cache):
        if node in cache:
            return cache[node]
        if node not in pred:
            cache[node] = 1
            return 1
        d = depth(pred[node][0], cache) + 1
        cache[node] = d
        return d

    while True:
        cache = {}
        depths = {a["id"]: depth(a["id"], cache) for a in actions}
        if max(depths.values()) < 4:
            break
        cand = [nid for nid, d in depths.items() if d == 4]
        if not cand:
            break
        del pred[cand[0]]

    kids = {}
    for child, (parent, p) in pred.items():
        kids.setdefault(parent, []).append(child)

    chains = []
    for a in actions:
        r = a["id"]
        if r in pred:
            continue
        if r not in kids or not kids[r]:
            continue
        child = kids[r][0]
        chain = [r, child]
        if child in kids and kids[child]:
            chain.append(kids[child][0])
        chains.append(chain)

    def parse_cond(opt):
        m = re.match(r"when the partner's ([^ ]+) is (low|high)$", opt)
        if not m:
            return None, None
        return m.group(1), m.group(2)

    needs, fades = {}, {}
    for a in actions:
        qid = f"needs|{a['id']}"
        if qid in probs:
            best = max(probs[qid].items(), key=lambda kv: kv[1])[0]
            v, level = parse_cond(best) if best != NEVER_BACKFIRES else (None, None)
            if best != NEVER_BACKFIRES and v:
                if level == "low":
                    needs[a["id"]] = [v, ">=", LOW]
                else:
                    needs[a["id"]] = [v, "<=", HIGH]
        qid = f"fades|{a['id']}"
        if qid in probs:
            best = max(probs[qid].items(), key=lambda kv: kv[1])[0]
            v, level = parse_cond(best) if best != ALWAYS_FULL else (None, None)
            if best != ALWAYS_FULL and v:
                if level == "high":
                    fades[a["id"]] = [v, ">=", HIGH]
                else:
                    fades[a["id"]] = [v, "<=", LOW]

    return {"chains": chains, "needs": needs, "fades": fades}


def true_table(effects) -> dict:
    """The TRUE rule table in the same format as a guess."""
    return {
        "chains": [list(c) for c in effects["chains"]],
        "needs": {a["id"]: list(a["needs"]) for a in effects["actions"] if "needs" in a},
        "fades": {a["id"]: list(a["fades"]) for a in effects["actions"] if "fades" in a},
    }


def _chain_edges(chains):
    edges = set()
    for c in chains:
        for i in range(len(c) - 1):
            edges.add((c[i], c[i + 1]))
    return edges


def _positions(chains, ids):
    pos = {i: 0 for i in ids}
    for c in chains:
        for i, nid in enumerate(c):
            pos[nid] = i + 1
    return pos


def _kind(op, key):
    if key == "needs":
        return "low" if op == ">=" else "high"
    return "high" if op == ">=" else "low"


def score_guess(guess, truth, ids) -> dict:
    """Compare a guessed rule table with the truth: chain edges (precision, recall, F1), positions in the chains,
    needs and fades matched by (variable, kind) or both absent, and their presence alone ("detect")."""
    ge, te = _chain_edges(guess["chains"]), _chain_edges(truth["chains"])
    tp, fp, fn = len(ge & te), len(ge - te), len(te - ge)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    gpos, tpos = _positions(guess["chains"], ids), _positions(truth["chains"], ids)
    out = {"edges": {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1},
           "position_acc": sum(gpos[i] == tpos[i] for i in ids) / len(ids)}
    for key in ("needs", "fades"):
        acc = det = 0
        for i in ids:
            g, t = guess[key].get(i), truth[key].get(i)
            det += (g is None) == (t is None)
            acc += (g is None and t is None) or (g is not None and t is not None and g[0] == t[0]
                                                 and _kind(g[1], key) == _kind(t[1], key))
        out[f"{key}_acc"], out[f"{key}_detect"] = acc / len(ids), det / len(ids)
    return out


def main():
    """Ask the LLM for the rules once per shuffled order of the actions, score each guess, save everything."""
    from decidekv import KV
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--resident", type=int, default=7)
    parser.add_argument("--shuffles", default="1,2,3")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    out = args.out or f"results/rule_conjecture_{re.sub(r'[^A-Za-z0-9]', '_', args.model)}.json"
    effects = json.load(open(os.path.join(here, "effects_chain.json"), encoding="utf8"))
    V, actions = effects["variables"], effects["actions"]
    ids, truth = [a["id"] for a in actions], true_table(effects)
    kv = KV(args.model, n_ctx=8192, kv_type="q8_0", resident=args.resident)
    runs = []
    for seed in [int(x) for x in args.shuffles.split(",")]:
        acts = shuffled_actions(actions, seed)
        probs, ms = ask(kv, acts, V)
        guess = guess_from_answers(probs, acts, V)
        sc = score_guess(guess, truth, ids)
        e = sc["edges"]
        print(f"shuffle {seed}: {ms / 1000:.1f} s  edges F1 {e['f1']:.2f} (P {e['precision']:.2f} R {e['recall']:.2f})"
              f"  positions {sc['position_acc']:.2f}  needs {sc['needs_acc']:.2f}  fades {sc['fades_acc']:.2f}",
              flush=True)
        runs.append({"seed": seed, "order": [a["id"] for a in acts], "ms": ms, "answers": probs, "guess": guess,
                     "score": sc})
    path = os.path.join(here, out)
    with open(path, "w", encoding="utf8") as fh:
        json.dump({"model": args.model, "runs": runs, "guess": runs[0]["guess"], "truth": truth}, fh, indent=1)
    print(path)


if __name__ == "__main__":
    main()

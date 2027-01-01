import numpy as np

from node_policy import NodePolicy, guess_candidates, guard

V = ["hunger", "trust", "calm", "attention", "cooperation"]
rules = {"a2_wrong": -0.25, "a3_wrong": -0.25, "context_wrong": -0.25, "loss_factor": 1.0, "fade_factor": 0.6,
         "recency": [0.5, 0.6, 0.7, 0.8]}
K = 7
ids = texts = list("abcdefg")
goal = {"conds": [["cooperation", ">=", 8]], "text": "t"}
G = np.zeros((K, 5))
G[:, 4] = 0.6
G[2, 4] = 1.0

C = {"guesses": [[{"name": "u", "from": ["a"], "to": ["c"]}],
                 [{"name": "v", "from": ["b"], "to": ["d"]}]]}


def make(seed=3, **kw):
    p = NodePolicy("x", V, ids, texts, rules, seed=seed, conditions=C, **kw)
    p.tau = 0.0
    p.chance = 0.0
    p.mean_effect = G
    p.sd[6] = 1.0
    p.new_partner()
    return p


def step(s, k, rng):
    ch = 0.3 * rng.standard_normal(5)
    if k == 2:
        ch[4] += 1.0
    return np.clip(s + ch, 0, 10)


def attempt(p, rng, n=12):
    acts = []
    s = np.full(5, 3.0)
    p.start_episode(s, goal)
    for _ in range(n):
        k = p.act(s, goal)
        acts.append(int(k))
        s2 = step(s, k, rng)
        p.observe(s, k, s2, goal)
        s = s2
        if s[4] >= 8:
            break
    return acts


# 1. guess_index=0 keeps today's behaviour
p = make(guess_index=0)
assert p.cand == guess_candidates(C["guesses"][0], ids), p.cand

# 2. guess_index="all": union of every guess, sorted and unique
p = make(guess_index="all")
assert p.cand == sorted(set(guess_candidates(C["guesses"][0], ids)) | set(guess_candidates(C["guesses"][1], ids))), p.cand

# 3. from_packets=True: candidates from consecutive pairs of the packets
p = make(from_packets=True)
p.packets = {(0, 4, 5)}
added = p.add_packet_candidates()
assert added == [(4, (0,)), (5, (4,))], added
assert (4, (0,)) in p.cand and (5, (4,)) in p.cand
assert p.cand == sorted(set(p.cand))
assert p.add_packet_candidates() == []
assert p.packet_cand_log == [{"attempt": len(p.history) - 1, "added": [["e", "a"], ["f", "e"]]}], p.packet_cand_log

# 4. from_packets=False and no argument: identical actions over 5 short attempts
p1 = make(from_packets=False)
p2 = make()
r1 = np.random.default_rng(23)
r2 = np.random.default_rng(23)
a1 = [attempt(p1, r1) for _ in range(5)]
a2 = [attempt(p2, r2) for _ in range(5)]
assert a1 == a2, (a1, a2)

# 5. wait_probes=True: start_probe builds a waiting trial
p = make(learn_duration=True, wait_probes=True)
p.need = {4: [(1,)]}
p.history = [[], []]
seq = p.start_probe()
g0 = guard(1, p.need, (), p.dur)
assert seq[:len(g0)] == g0, seq
assert seq[len(g0) - 1] == 1, seq
fill = seq[len(g0):len(seq) - 1]
assert 1 <= len(fill) <= 3, fill
for j in fill:
    assert j not in (1, 4) and j not in p.need, fill
assert seq[-1] == 4, seq
assert p.probing, p.probing
assert p.probe_count[1] == 1, p.probe_count
assert p.nqueue == seq, (p.nqueue, seq)
assert len(p.probe_log) == 1, p.probe_log
for _ in range(p.probe_max - 1):
    p.start_probe()
assert p.start_probe() is None

print("OK")
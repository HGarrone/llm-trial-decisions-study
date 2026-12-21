import numpy as np
from antibandit import RULES, ChainPartner, plan_action
from condition_world import ConditionPartner
from world import load_effects, make_partners
eff = load_effects("effects_cond.json"); V = eff["variables"]; P = make_partners(eff, 2)[1]; K = len(P.ids); ids = P.ids
perm = list(np.random.default_rng(0).permutation(K)); cp = ConditionPartner(P, perm, eff, RULES); sh = [ids[k] for k in perm]; ix = sh.index
s = np.array([5, 5, 5.5, 5, 4.5])
def run(seq):
    m = cp.memory; out = []
    for a in seq: t, m = cp.transition(s, ix(a), m); out.append((t - s).round(3))
    return out, m
cp.reset(); good = lambda q, v: run(q)[0][-1][v] > 1.0
assert good(["eye_contact", "demo_lever", "guide_hand"], 4) and good(["say_name", "demo_lever", "guide_hand"], 4) and not good(["demo_lever", "guide_hand"], 4)
assert good(["sit_near", "offer_treat", "groom"], 1) and good(["lower_voice", "calm_gesture", "groom"], 1) and not good(["groom"], 1)
assert good(["lower_voice", "calm_gesture", "ignore", "groom"], 1) and not good(["lower_voice", "calm_gesture", "ignore", "share_food", "groom"], 1)
assert good(["sit_near", "say_name", "show_object", "start_game"], 3) and not good(["say_name", "show_object", "start_game"], 3)
assert not good(["sit_near", "ignore", "shout", "say_name", "show_object", "start_game"], 3)
o, m = run(["sit_near", "say_name"]); assert dict(m[3]) == {"near": 3, "watching": 2} and m[0] == ix("say_name") and m[2] is True and m[1] == (ix("say_name"), ix("sit_near"))
old = ChainPartner(P, perm, eff, RULES); a = old.transition(s, ix("shout"), old.memory)[0]; assert np.allclose(a, cp.transition(s, ix("shout"), cp.memory)[0])
z = np.ones(5); n = cp.memory; assert not np.allclose(cp.transition(s, 0, n, z)[0], cp.transition(s, 0, n)[0]) and cp.memory == n
cp.step(s, ix("sit_near"), z); assert dict(cp.memory[3]) == {"near": 4}; cp.reset(); assert cp.memory == (-1, (), False, ())
assert 0 <= plan_action(cp, s, cp.memory, eff["goals"][0], V, 3, 10) < K
print("ok")

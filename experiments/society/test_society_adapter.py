"""Test di society_adapter: si lancia con `python test_society_adapter.py`."""

from pathlib import Path

from society_adapter import *  # noqa: F403  (also puts PAI-Society on the path)
from society.world import load_roster

R = load_roster(SOCIETY_HOME)
S = scenarios()


def play(env, macros):
    for k in macros:
        if env.done():
            break
        env.step(k)
    return env.success()


# 1. stato iniziale su leva_doppia
env = SocietyEnv(S["leva_doppia"], R)
s = env.reset(0)
assert s.shape == (5,), s.shape
assert all(0 <= v <= 10 for v in s), s
assert s[4] == 0, s
assert s[0] == 10, s          # il premio e' dietro la porta chiusa

# 2. leva_doppia con le macro-azioni
ok = 0
for seed in range(10):
    env = SocietyEnv(S["leva_doppia"], R)
    env.reset(seed)
    ok += play(env, [0, 1, 1, 1, 4, 4])
print("leva_doppia macro:", ok, "/10")
assert ok >= 8, ok

# 3. masso_pesante
ok = 0
for seed in range(10):
    env = SocietyEnv(S["masso_pesante"], R)
    env.reset(seed)
    ok += play(env, [2, 3, 3, 3, 4, 4])
print("masso_pesante macro:", ok, "/10")
assert ok >= 8, ok

# 4. masso_leva
ok = 0
for seed in range(10):
    env = SocietyEnv(S["masso_leva"], R)
    env.reset(seed)
    ok += play(env, [2, 3, 0, 1, 1, 1, 4, 4])
print("masso_leva macro:", ok, "/10")
assert ok >= 8, ok

ok = sum(heuristic_episode(S["masso_leva"], R, seed)[0] for seed in range(10))
print("masso_leva euristica:", ok, "/10")
assert ok <= 2, ok

# 5. leva_doppia con l'euristica
ok = sum(heuristic_episode(S["leva_doppia"], R, seed)[0] for seed in range(10))
print("leva_doppia euristica:", ok, "/10")
assert ok >= 9, ok

print("all ok")
"""Reference: both agents with the hand-written policy; and Ada at random among legal moves."""
import random, sys, time
from pathlib import Path
from society_adapter import SOCIETY_HOME, scenari_src  # puts PAI-Society on the path
from society.world import World, load_roster
from society.policies import EuristicaPolicy, CasoPolicy, Experience
roster = load_roster(SOCIETY_HOME); S = scenari_src.scenari()
def episode(name, seed, ada):
    w = World.from_json(S[name], roster, turni_max=80, drift=-1, req_ttl=6, seed=seed)
    rng = random.Random(seed); eu = EuristicaPolicy(rng); ca = CasoPolicy(rng); ex = {n: Experience(None) for n in w.agents}
    first = list(w.agents)[0]
    while not w.finished():
        ch = {}
        for n, a in w.agents.items():
            pol = (ca if ada == "caso" else eu) if n == first else eu
            ch[n] = pol.decide(w, a, w.options(a), ex[n])
        w.step(ch)
        if w.metrics["fine"]: break
    return bool(w.metrics["fine"]), w.tick
for name in ["leva_doppia", "masso_pesante", "caccia_al_cervo", "aiuto"]:
    for ada in ["euristica", "caso"]:
        r = [episode(name, s, ada) for s in range(30)]
        ok = [t for f, t in r if f]
        print(f"{name:16s} Ada={ada:9s} solved {len(ok)}/30  turns {sum(ok)/max(1,len(ok)):.1f}")

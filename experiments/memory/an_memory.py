"""Memory of similar cases: new series 224-247, conditions A (LLM guess), E (learned effects), PC (packets + cases),
F (all three); paired differences against A, U by bootstrap (k = 2)."""
import json, sys, numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else "r4b"   # folder of the coM_*_224.json files
C = ("A", "E", "PC", "F"); R = {c: {r["series"]: r for r in json.load(open(f"{D}/coM_{c}_224.json"))["res"]} for c in C}
S = sorted(R["A"]); rng = np.random.default_rng(0)
def U(d): return 2 * np.std([np.mean(rng.choice(d, len(d))) for _ in range(4000)])
cut = {"all 100": slice(0, 100), "first 30": slice(0, 30), "last 30": slice(70, 100)}
for c in C:
    line = "  ".join(f"{k} {np.mean([100*np.mean(R[c][s]['succ'][sl]) for s in S]):5.1f}" for k, sl in cut.items())
    print(f"{c:3s} success {line}   ms/decision {np.mean([np.mean(R[c][s]['ms']) for s in S]):.2f}")
for c in C[1:]:
    for k, sl in cut.items():
        d = np.array([100 * (np.mean(R[c][s]["succ"][sl]) - np.mean(R["A"][s]["succ"][sl])) for s in S])
        print(f"{c} - A, {k}: {d.mean():+5.1f} ± {U(d):.1f}   (series better/worse/same {sum(d>0)}/{sum(d<0)}/{sum(d==0)})")

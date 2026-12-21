import json, sys, numpy as np
e = json.load(open('effects_cond.json'))
T = {(a, b) for b, cs in e['requires'].items() for c in cs for a in e['conditions'][c]['from']}
def load(l, first=200):
    r = json.load(open(f'r4b/{l}_{first}.json'))['res']; return {x['series']: x for x in r}
def U(d, n=4000, rng=np.random.default_rng(0)):
    d = np.asarray(d, float); return 2 * np.std([d[rng.integers(len(d), size=len(d))].mean() for _ in range(n)])
labels = sys.argv[2:]; first = int(sys.argv[1]); R = {l: load(l, first) for l in labels}
ser = sorted(R[labels[0]])
for l in labels:
    a = np.array([np.mean(R[l][s]['succ']) * 100 for s in ser]); l30 = np.array([np.mean(R[l][s]['succ'][-30:]) * 100 for s in ser])
    ms = np.median([m for s in ser for m in R[l][s]['ms']])
    line = f'{l:10s} all {a.mean():5.1f} +- {U(a):4.1f}  last30 {l30.mean():5.1f} +- {U(l30):4.1f}  ms {ms:.1f}'
    if R[l][ser[0]].get('need') is not None:
        fin = [R[l][s]['need'][-1]['need'] if R[l][s]['need'] else {} for s in ser]
        pairs = [(alt[-1], k) for f in fin for k, alts in f.items() for alt in alts]
        dbl = sum(len(alt) == 2 for f in fin for alts in f.values() for alt in alts)
        line += f'  final links {len(pairs)} true {sum(p in T for p in pairs)} double {dbl}'
    print(line)
base = labels[0]
for l in labels[1:]:
    d = np.array([(np.mean(R[l][s]['succ']) - np.mean(R[base][s]['succ'])) * 100 for s in ser])
    d30 = np.array([(np.mean(R[l][s]['succ'][-30:]) - np.mean(R[base][s]['succ'][-30:])) * 100 for s in ser])
    print(f'{l} - {base}: all {d.mean():+.1f} +- {U(d):.1f}   last30 {d30.mean():+.1f} +- {U(d30):.1f}')

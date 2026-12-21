import json, time

from society_adapter import MACROS
from society_series import run_series, summary

flat = {"answers": {}, "effects": {id_: [0.0] * 5 for id_, _ in MACROS}}
with open("flat_guess.json", "w") as f:
    json.dump(flat, f)

r = run_series(("leva_doppia", "random", 0, flat, 5))
assert len(r["runs"]) == 5
for rec in r["runs"]:
    assert set(rec) == {"success", "turns", "steps", "actions", "ms", "wrong"}
    assert all(0 <= a <= 7 for a in rec["actions"])
    assert len(r["runs"][0]["ms"]) == r["runs"][0]["steps"]

times = {}
for method in ("linucb", "conjecture-ucb", "refute", "packets", "heuristic"):
    t0 = time.perf_counter()
    rm = run_series(("leva_doppia", method, 0, flat, 5))
    times[method] = time.perf_counter() - t0
    assert len(rm["runs"]) == 5
    for rec in rm["runs"]:
        assert set(rec) == {"success", "turns", "steps", "actions", "ms", "wrong"}
        if method != "heuristic":
            assert all(0 <= a <= 7 for a in rec["actions"])
            assert len(rec["ms"]) == rec["steps"]
    if method == "heuristic":
        assert sum(x["success"] for x in rm["runs"]) >= 4, "heuristic: fewer than 4 successes"

assert 0.0 <= summary([r, r])["all"][0] <= 100.0

for m, t in times.items():
    print(m, f"{t:.2f}s")
print("all ok")
from node_policy import guess_candidates, guess_need, guard, NodePolicy
ids = ["a", "b", "c", "d", "e"]
g = [{"name": "w", "from": ["a", "b", "zz"], "to": ["c", "d"]}, {"name": "n", "from": ["e"], "to": ["d", "e"]}]
c = guess_candidates(g, ids)
assert c == sorted({(2, (0,)), (2, (1,)), (3, (0,)), (3, (1,)), (3, (4,)), (3, (0, 4)), (3, (4, 0)), (3, (1, 4)), (3, (4, 1))}), c
assert guess_need(c) == {2: [(0,), (1,)], 3: [(0,), (1,), (4,)]}, guess_need(c)
need = {2: [(0,)], 4: [(1, 3)]}
assert guard(2, need, ()) == [0, 2] and guard(2, need, ((0, True),)) == [2] and guard(3, need, ()) == [3]
assert guard(4, need, ()) == [1, 3, 4] and guard(4, need, ((7, True), (1, True))) == [3, 4]
assert issubclass(NodePolicy, object) and hasattr(NodePolicy, "raise_links")
print("ok")

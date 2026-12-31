"""Test of durations in conditions.py."""
import numpy as np

from conditions import holds_alt, Evidence, EvidenceCache, learn_durations


def test_holds_alt():
    assert holds_alt((3,), {3: 2}) is False
    assert holds_alt((3,), {3: 2}, {3: 2}) is True
    assert holds_alt((3,), {3: 3}, {3: 2}) is False
    assert holds_alt((5, 3), {3: 1, 5: 3}) is True


def make_history(K=6):
    """200 attempts of 8 random actions. Action 4 raises variable 0 by 1.0 only if action 1 was
    done at most 3 actions before (otherwise 0.0); noise N(0, 0.3) on every variable."""
    rng = np.random.default_rng(0)
    s = np.full(5, 5.0)
    last1 = -100
    step = 0
    history = []
    for _ in range(200):
        attempt = []
        for _ in range(8):
            k = int(rng.integers(K))
            y = np.zeros(5)
            if k == 4 and step - last1 <= 3:
                y[0] = 1.0
            y = y + rng.normal(0.0, 0.3, 5)
            attempt.append((s.copy(), k, y))
            if k == 1:
                last1 = step
            s = s + y
            step += 1
        history.append(attempt)
    return history


def test_learn_durations():
    K = 6
    G = np.zeros((K, 5))
    G[:, 0] = 1.0
    need = {4: [(1,)]}
    history = make_history(K)
    d = learn_durations(history, need, K, G)
    assert d == {1: 3}, d
    le3 = Evidence(history, need, K, G, dur={1: 3}).log_evidence()
    le1 = Evidence(history, need, K, G, dur={1: 1}).log_evidence()
    assert le3 > le1, (le3, le1)


def test_default_unchanged():
    K = 6
    G = np.zeros((K, 5))
    G[:, 0] = 1.0
    need = {4: [(1,)]}
    history = make_history(K)
    a = Evidence(history, need, K, G)
    b = Evidence(history, need, K, G, dur={})
    assert np.array_equal(a._X, b._X)
    assert np.array_equal(a.left, b.left)
    assert np.array_equal(a.C, b.C)


def test_cache():
    K = 6
    G = np.zeros((K, 5))
    G[:, 0] = 1.0
    need = {4: [(1,)]}
    history = make_history(K)
    cache = EvidenceCache()
    c1 = Evidence(history, need, K, G, cache=cache, dur={1: 3})
    c2 = Evidence(history, need, K, G, dur={1: 3})
    assert np.array_equal(c1._X, c2._X)
    assert np.array_equal(c1.left, c2.left)


test_holds_alt()
test_learn_durations()
test_default_unchanged()
test_cache()
print("ALL OK")
"""python -m pytest checks/check_step1.py"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))
import data  # noqa: E402
import reach  # noqa: E402

SET = dict(networks=["a", "b", "c", "d"], too_low=0.75, stop_if_networks_too_low=2)


def test_best_recall_matches_a_slow_search():
    rng = np.random.default_rng(1)
    for _ in range(50):
        y, s = rng.integers(0, 2, 200), rng.integers(0, 30, 200) / 30
        slow = max([(s[y == 1] >= c).mean() for c in np.unique(s) if (s[y == 0] >= c).mean() <= 0.05], default=0)
        got, cut = reach.best_recall(y, s)
        assert got == slow and (s[y == 0] >= cut).mean() <= 0.05


def test_ties_are_not_split():
    assert reach.best_recall(np.array([1, 0, 1, 0]), np.ones(4))[0] == 0


def test_equal_inputs_share_one_answer():
    x = np.array([[1.0]] * 10 + [[2.0]] * 100)
    y = np.array([1] * 5 + [0] * 5 + [0] * 100)
    assert reach.equal_input_limit(x, y) == 1.0  # 5 of 105 normal flows: allowed
    y[10:] = 1
    assert reach.equal_input_limit(x, y) == 100 / 105  # the mixed inputs would alarm on every normal flow


def test_groups_stay_on_one_side_and_split_repeats():
    g = np.random.default_rng(2).integers(0, 500, 5000).astype(np.uint64)
    a, b = data.split(dict(group=g), 11, 300, 2000)
    assert not set(g[a]) & set(g[b]) and len(set(a)) == len(a) <= 300 and len(b) == 2000
    assert all((u == v).all() for u, v in zip((a, b), data.split(dict(group=g), 11, 300, 2000)))


def test_copied_formulas_equal_the_original():
    spec = importlib.util.spec_from_file_location("original", CODE.parents[1] / "src/xids/features.py")
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    p = np.random.default_rng(3).integers(0, 2000, (500, 6)).astype(float)
    p[:, 1] += 1
    p[:, 5] %= 2
    assert (data.features(p) == original.features(p)).all() and data.NAMES == original.NAMES


def test_stop_rule():
    rows = lambda v: [dict(network=n, model=m, recall=r) for n, r in zip("abcd", v) for m in ("forest", "lightgbm")]
    assert reach.verdict(rows([0.9, 0.9, 0.9, 0.1]), SET)["go_on"]
    assert not reach.verdict(rows([0.9, 0.9, 0.74, 0.1]), SET)["go_on"]
    assert reach.verdict(rows([0.9, 0.9, 0.75, 0.1]), SET)["go_on"]

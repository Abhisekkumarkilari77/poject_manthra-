"""python -m pytest checks/check_context.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import context  # noqa: E402


def made_up(seed, n=3000, minutes=90):
    r = np.random.default_rng(seed)
    return dict(sender=r.integers(0, 12, n), receiver=r.integers(0, 15, n), port=r.integers(0, 40, n), minute=1000 + np.sort(r.integers(0, minutes, n)),
                no_reply=r.integers(0, 2, n), kind=r.integers(0, 6, n))


def test_fast_equals_slow():
    for seed in range(4):
        d = made_up(seed)
        i = np.random.default_rng(seed).choice(3000, 300, replace=False)
        assert np.allclose(context.inputs(d, i)[0], [context.slow(d, j) for j in i], atol=1e-5)


def test_later_flows_change_nothing():
    d = made_up(9)
    early = np.flatnonzero(d["minute"] <= 1040)
    cut = {k: v[early] for k, v in d.items()}
    for a, b in zip(context.inputs(d, early), context.inputs(cut, early)):
        assert np.allclose(a, b)


def test_order_of_rows_does_not_matter():
    d, r = made_up(5), np.random.default_rng(0).permutation(3000)
    a, b = context.inputs(d, np.arange(3000)), context.inputs({k: v[r] for k, v in d.items()}, np.arange(3000))
    assert np.allclose(a[0][r], b[0]) and np.allclose(a[1][r], b[1])


def test_relative_form_by_hand():
    d = made_up(7)
    plain, rel = context.inputs(d, np.arange(3000))
    step = np.floor(plain[:, 0].astype(np.float64) * 8 + 1e-6)
    for i in (50, 1500, 2990):
        hour = (d["minute"] <= d["minute"][i]) & (d["minute"] > d["minute"][i] - 60)
        assert abs(((step[hour] < step[i]).sum() + 0.5 * (step[hour] == step[i]).sum()) / hour.sum() - rel[i, 0]) < 1e-5
    assert (rel[:, context.COUNTS] >= 0).all() and (rel[:, context.COUNTS] <= 1).all()


def test_a_flood_stands_out():
    d = made_up(3)
    n = 2000
    flood = dict(sender=np.full(n, 99), receiver=np.zeros(n, int), port=np.full(n, 80), minute=np.full(n, 1050), no_reply=np.ones(n, int), kind=np.full(n, 77))
    both = {k: np.r_[d[k], flood[k]] for k in d}
    x = context.inputs(both, np.arange(3000, 3000 + n))[0]
    assert np.allclose(x[:, 0], np.log1p(n)) and (x[:, 3] == 1).all() and (x[:, 9] == 1).all()


def test_slices_give_the_same_numbers():
    d = made_up(11, 6000, 400)
    ask = np.random.default_rng(1).permutation(6000)[:4000]
    whole, cut = context.inputs(d, ask), context.inputs_in_slices(d, ask, most=500, recount=50)
    assert np.allclose(whole[0], cut[0]) and np.allclose(whole[1], cut[1]) and cut[2] == 50 and cut[3] < 1e-5

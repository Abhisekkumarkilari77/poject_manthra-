import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine  # noqa: E402
import run  # noqa: E402


def test_g1_boundaries():
    assert engine.g1_passes(tp=80, fp=5, tn=95, fn=20)
    assert not engine.g1_passes(tp=79, fp=5, tn=95, fn=21)
    assert not engine.g1_passes(tp=80, fp=6, tn=94, fn=20)
    assert engine.g1_passes(tp=0, fp=5, tn=95, fn=0) is None
    assert engine.g1_passes(tp=80, fp=0, tn=0, fn=20) is None


def test_g8_gain_is_strict():
    assert not run.gain_passes(Fraction(1, 100), 0.001)
    assert run.gain_passes(Fraction(10001, 1000000), 0.001)
    assert not run.gain_passes(Fraction(1, 10), 0.0)


def test_one_failed_or_missing_run_blocks_the_gate():
    ids = [f"r{i}" for i in range(12)]
    assert run.gate(ids, {i: True for i in ids}) is True
    assert run.gate(ids, {**{i: True for i in ids}, "r3": False}) is False
    with pytest.raises(ValueError):
        run.gate(ids, {i: True for i in ids[:11]})
    with pytest.raises(ValueError):
        run.gate(ids[:11] + ["r0"], {i: True for i in ids[:11]})
    assert run.gate(ids, {**{i: True for i in ids}, "r3": None}) is None


def broker(budget=3):
    return engine.Broker(np.array([1, 0, 1, 0, 1]), np.array([True, True, True, False, True]),
                         np.array([0.0, 1.0, 2.0, 3.0, 50.0]), budget, delay=10)


def test_broker_refuses_truth_budget_and_future():
    for ids, why in (([3], "evaluation"), ([4], "not completed"), ([0, 0], "twice")):
        with pytest.raises(PermissionError, match=why):
            broker().request(ids, now=5)
    with pytest.raises(PermissionError, match="budget"):
        broker(budget=2).request([0, 1, 2], now=5)
    b = broker()
    b.request([0, 1], now=5)
    assert len(b.released(14)[0]) == 0
    ids, labels = b.released(15)
    assert ids.tolist() == [0, 1] and labels.tolist() == [1, 0]


def test_blocks_cover_the_stream_and_keep_ties_together():
    start = np.array([0, 1, 2, 3, 4, 4, 4, 5, 6, 7], dtype=float)
    spans = engine.blocks(start, warmup=2, size=3)
    assert spans[0][0] == 2 and spans[-1][1] == 10
    assert all(a == b for (_, a), (b, _) in zip(spans, spans[1:]))
    assert all(start[a] != start[a - 1] for a, _ in spans)


def test_cautious_cut_needs_support():
    assert engine.cautious_cut(np.linspace(0, 1, 30), alpha=0.2) is None
    cut = engine.cautious_cut(np.linspace(0, 1, 100), alpha=0.2)
    assert (np.linspace(0, 1, 100) >= cut).mean() < 0.05


def stream(n=1200):
    rng = np.random.default_rng(0)
    y = (rng.random(n) < 0.3).astype(int)
    x = (rng.normal(size=(n, 13)) + y[:, None] * 1.5).astype(np.float32)
    return dict(x=x, y=y, start=np.arange(n, dtype=float), available=np.arange(n, dtype=float),
                lane=rng.random(n) < 0.3)


SMALL = dict(warmup=200, block=200, delay=5, budget=90, rate=0.04, trees=10, jobs=1)


def test_future_changes_leave_earlier_predictions_unchanged():
    t = stream()
    source = (t["x"][:300], t["y"][:300])
    queries = {1: 30, 2: 30, 3: 30}
    first = run.replay(t, source, queries, seed=1, **SMALL)
    cut = first["spans"][2][1]
    changed = {k: v.copy() for k, v in t.items()}
    changed["x"][cut:] += 100
    changed["y"][cut:] = 1 - changed["y"][cut:]
    second = run.replay(changed, source, queries, seed=1, **SMALL)
    seen = first["ids"] < cut
    assert np.array_equal(first["alarm"][seen], second["alarm"][seen])
    assert np.array_equal(first["queried"][:60], second["queried"][:60])
    assert len(first["queried"]) == 90 and t["lane"][first["queried"]].all() and not t["lane"][first["ids"]].any()


def test_dropped_feature_cannot_change_a_subset_prediction():
    t = stream()
    source = (t["x"][:300], t["y"][:300])
    a = run.replay(t, source, {1: 60}, seed=1, columns=[0, 1, 2], **SMALL)
    changed = dict(t, x=t["x"].copy())
    changed["x"][:, 5] += 50
    b = run.replay(changed, source, {1: 60}, seed=1, columns=[0, 1, 2], **SMALL)
    assert np.array_equal(a["alarm"], b["alarm"])

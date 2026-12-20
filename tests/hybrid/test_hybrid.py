import itertools
import numpy as np
import pytest
from threadpoolctl import threadpool_limits
from src.features.scale_free_features import CONTRACT, features, ratios, protocol_codes
from src.hybrid import adaptation, downstream
from src.hybrid.data import split
from src.hybrid.training import train_models
from src.hybrid.models import operating_points
from src.hybrid.evaluation import partition_check, passed
from types import SimpleNamespace


def test_contract():
    x = np.array([[1, 4], [0, 0], [3, 0]])
    f = features(x, [6, "udp", None], x * 7)
    assert np.isfinite(f.to_numpy(float)).all()
    assert f.packet_backward_zero.tolist() == [False, True, True]
    assert f.proto_missing.tolist() == [False, False, True]
    assert np.allclose(ratios(x), ratios(x * 8))
    assert np.allclose(ratios(x)[:, 4:], ratios(x[:, ::-1])[:, 4:])
    assert protocol_codes(["tcp", 17, "1", "esp", None]).tolist() == list(range(5))
    with pytest.raises(ValueError):
        ratios(-x)


def test_no_group_overlap():
    groups = np.repeat(np.arange(40), 4)
    d = SimpleNamespace(raw=groups, groups=groups)
    for source in (False, True):
        parts = split(groups, 11, source)
        partition_check(d, parts)
        assert sum(map(len, parts)) == len(groups)
    with pytest.raises(ValueError):
        partition_check(d, [np.array([0]), np.array([1])])


def test_thresholds_exact_and_ties():
    y = np.r_[np.zeros(20, int), np.ones(20, int)]
    p = np.r_[np.zeros(18), 0.7, 0.8, np.repeat(0.8, 13), np.repeat(0.7, 7)]
    a, b = operating_points(y, p)
    assert a["threshold"] == 0.8 and b["threshold"] == 0.7
    for point in (a, b):
        h = p >= point["threshold"]
        assert h[y == 1].mean() == point["recall"]
        assert h[y == 0].mean() == point["fpr"]
    assert all(r["threshold"] is None for r in operating_points(y, p * 0))
    assert not passed(
        dict(balanced_accuracy=0.7, attack_recall=0.9, fpr=0.201, collapse=False)
    )


def test_ot_structural_zeros_and_target_labels():
    x = np.array([[1, 0, 1, 0], [1, 2, 3, 0], [1, 4, 5, 1]], float)
    t = x.copy()
    t[:, 1:3] *= 10
    m = adaptation.fit_adaptation(x, t, CONTRACT, adaptation.Config(strength=1))
    assert np.allclose(m.transform(t), x)
    with pytest.raises(ValueError):
        adaptation.fit_adaptation(
            x, np.c_[t, np.ones(len(t))], CONTRACT, adaptation.Config()
        )
    assert adaptation.prior_em(np.full(5, 0.7), 0.4) == (0.4, False)


def test_projection_protects_source_direction():
    rng = np.random.default_rng(5)
    x = rng.integers(0, 4, (400, 4)).astype(float)
    y = (x[:, 1] > x[:, 2]).astype(int)
    t = x.copy()
    t[:, 2] *= 20
    m = adaptation.fit(x, y, t, adaptation.Config(gamma=1, rank=2))
    assert np.allclose(m.matrix @ m.matrix, m.matrix)
    a = ratios(x[:, 1:3])
    w = adaptation.linear(a, y).coef_
    assert np.allclose(w @ m.matrix, w)
    assert m.diagnostics["zero_changes"] == 0


def test_policy_matches_exhaustive():
    rng = np.random.default_rng(11)
    for _ in range(100):
        y = rng.integers(2, size=30)
        h = rng.random(30) < 0.4
        r = rng.integers(5, size=30)

        def cost(t):
            mask = r <= np.where(h, t[1], t[0])
            b = mask & (y == 0)
            if (
                mask.mean() < 0.8
                or not b.any()
                or h[b].mean() > 0.35
                or (h & ~mask & (y == 1)).any()
            ):
                return np.inf
            return (y[mask] != h[mask]).mean()

        answer = downstream.policy(y, h, r, 0.8, 0.35)
        optimum = min(map(cost, itertools.product(range(-1, 5), repeat=2)))
        assert (np.inf if answer is None else cost(answer)) == optimum


@pytest.mark.parametrize("adapt", [False, True])
def test_fit_and_explanation(adapt):
    rng = np.random.default_rng(12)
    x = rng.integers(0, 4, (700, 4)).astype(float)
    y = (x[:, 1] > x[:, 2]).astype(int)
    g = np.repeat(np.arange(40), 10)
    with threadpool_limits(limits=1):
        m, _, _, (oof, _), _ = train_models(
            (x[:400], y[:400], g),
            (x[400:500], y[400:500]),
            (x[500:600], y[500:600]),
            ("LR", "B08", 12),
            x[600:] if adapt else None,
            adaptation.Config(),
        )
        assert np.isfinite(oof).all()
        assert len(m.choices) == (4 if adapt else 2)
        base, output, phi = downstream.shapley(m, x[:10], "SH06")
        assert np.allclose(base + phi.sum(1), output)
        assert np.allclose(output[:, 2], m.score(m.predict(x[:10])[0], "SH06"))


def test_all_benign_anchors():
    from src.hybrid.models import anchor_fit, anomaly

    rng = np.random.default_rng(23)
    x = rng.normal(size=(250, 6))
    p = np.zeros(250)
    with threadpool_limits(limits=1):
        for i in range(1, 9):
            model = anchor_fit(f"B{i:02}", x, p, 23)
            scores = anomaly(model, x[:10], np.ones(10))
            assert scores.shape == (10,) and np.isfinite(scores).all()

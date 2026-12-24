"""Leakage and protocol tests for the few-shot Gap 1 study. Synthetic data only."""
import numpy as np

from scripts.run_fewshot_gap1 import (draw_labels, evaluate, fit_arm, pool_test_split,
                                      threshold_at_cap)

CFG = dict(trees=20, min_samples_leaf=2, cv_folds=5)
GATE = dict(balanced_accuracy=0.65, attack_recall=0.65, fpr=0.20)


def _data(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    x = rng.normal(y[:, None] * 1.5, 1.0, (n, 4))
    groups = rng.integers(0, n // 2, n)
    return x, y, groups


def test_pool_and_test_share_no_signature_group():
    _, _, groups = _data()
    pool, test = pool_test_split(groups, 11, 0.5, 500)
    assert len(test) == 500 and not np.intersect1d(groups[pool], groups[test]).size


def test_labels_come_only_from_the_pool():
    _, y, groups = _data()
    pool, test = pool_test_split(groups, 11, 0.5, 10_000)
    for sampling in ("random", "balanced"):
        labelled = draw_labels(y, pool, 100, sampling, 11)
        assert len(labelled) == 100 and len(set(labelled)) == 100
        assert np.isin(labelled, pool).all() and not np.isin(labelled, test).any()
    assert np.bincount(y[draw_labels(y, pool, 100, "balanced", 11)]).tolist() == [50, 50]


def test_test_labels_cannot_change_the_model_or_threshold():
    x, y, groups = _data()
    pool, test = pool_test_split(groups, 22, 0.5, 10_000)
    labelled = draw_labels(y, pool, 200, "balanced", 22)
    source = (x[pool[:500]], y[pool[:500]])
    flipped = y.copy()
    flipped[test] = 1 - flipped[test]
    for arm in ("target_only", "source_plus_target"):
        outputs = []
        for labels in (y, flipped):
            model, oof = fit_arm(arm, CFG, 22, x[labelled], labels[labelled], groups[labelled], source)
            outputs.append((threshold_at_cap(labels[labelled], oof, 0.1), model.predict_proba(x[test])[:, 1]))
        assert outputs[0][0] == outputs[1][0]
        np.testing.assert_array_equal(outputs[0][1], outputs[1][1])


def test_threshold_respects_the_cap_on_labelled_flows():
    x, y, _ = _data()
    score = x[:, 0]
    t = threshold_at_cap(y, score, 0.05)
    assert (score[y == 0] >= t).mean() <= 0.05


def test_flagging_everything_or_nothing_never_passes():
    y = np.r_[np.zeros(10, int), np.ones(90, int)]
    assert not evaluate(y, np.ones(100), 0.5, GATE)["gate_pass"]
    assert not evaluate(y, np.zeros(100), 0.5, GATE)["gate_pass"]
    assert evaluate(y, y.astype(float), 0.5, GATE)["gate_pass"]

"""Unit tests for Gap 5 mixed-class cohorts, normalized fidelity, and conditional separation."""

from __future__ import annotations

import numpy as np

from src.explainability.cohort_builder import sample_mixed_cohort
from src.explainability.conditional_separation import class_conditional_separation, separation_estimate
from src.explainability.normalized_fidelity import compute_deletion_metrics


def test_mixed_cohort_unique_and_reproducible() -> None:
    y = np.array([0] * 400 + [1] * 400)
    idx1, m1 = sample_mixed_cohort(y, n_total=500, seed=42)
    idx2, m2 = sample_mixed_cohort(y, n_total=500, seed=42)
    assert np.array_equal(idx1, idx2)
    assert m1["sampled_total"] == 500
    assert m1["n_benign"] == 250
    assert m1["n_attack"] == 250
    assert m1["unique_ids"] == 500


def test_normalized_fidelity_denominator_bounds() -> None:
    p_orig = np.array([0.05, 0.50, 0.95])
    p_mask = np.array([0.25, 0.40, 0.55])
    y_pred = np.array([0, 1, 1])
    out = compute_deletion_metrics(p_orig, p_mask, y_pred)
    assert np.all(out["denominator"] >= 0.5)
    assert np.all(out["denominator"] <= 1.0)
    assert np.all(out["fidelity_norm"] >= out["fidelity_orig"])


def test_single_outcome_marks_undefined() -> None:
    scores = np.linspace(0.1, 0.5, 50)
    correct = np.ones(50, dtype=bool)
    res = separation_estimate(scores, correct, min_support=20)
    assert res["status"] == "undefined"
    assert np.isnan(res["separation"])


def test_class_conditional_separation_returns_both_classes() -> None:
    rng = np.random.default_rng(11)
    scores = rng.uniform(0.0, 0.5, size=200)
    correct = rng.integers(0, 2, size=200).astype(bool)
    yp = np.array([0] * 100 + [1] * 100)
    rows = class_conditional_separation(scores, correct, yp, min_support=20)
    assert len(rows) == 2
    assert all(r["status"] == "defined" for r in rows)

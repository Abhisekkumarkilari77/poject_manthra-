import numpy as np
import pytest

from src.attacks.attack_evaluation import paired_robustness_metrics
from src.defense.risk_fusion import aurc, risk_evaluation_metrics
from src.defense.selective_gate import evaluate_selective_policy
from src.evaluation.remaining_replay import diagnostics, quality
from src.explainability.reliability import (
    explanation_reliability_by_correctness,
    model_randomisation_cosine,
    numerical_additivity,
)


def test_risk_metrics_rank_errors_and_capture():
    correct = np.array([True, False, True, False])
    risk = np.array([0.9, 0.8, 0.2, 0.7])
    metrics = risk_evaluation_metrics(correct, risk, capture_fraction=0.5)
    assert 0.0 <= metrics["aurc"] <= 1.0
    assert 0.0 <= metrics["error_auc"] <= 1.0
    assert 0.0 <= metrics["highest_risk_error_capture"] <= 1.0


def test_aurc_rejects_misaligned_arrays():
    with pytest.raises(ValueError, match="same length"):
        aurc(np.array([True]), np.array([0.1, 0.2]))


def test_selective_policy_freezes_source_threshold_and_enforces_limits():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.8, 0.9, 0.7])
    risk = np.array([0.1, 0.2, 0.3, 0.4])
    hard = np.zeros(4, dtype=bool)
    result = evaluate_selective_policy(
        y, p, risk, hard, source_threshold=0.3,
        minimum_coverage=0.5, maximum_fpr=0.5,
    )
    assert result["coverage"] == 0.75
    assert result["auto_recall"] == 0.5
    assert result["attack_recall_accepted"] == 1
    assert result["inspection_rate"] == 0.25
    assert result["feasible"]


def test_target_diagnostics_distinguish_rank_and_quantile_ties():
    y = np.ones(10, dtype=int)
    d = dict(p=np.ones(10), R=np.zeros(10), hard_invalid=np.zeros(10, dtype=bool))
    fixed, adaptive = diagnostics(y, d, .5, 11)
    assert fixed["mode"] == "fixed_80" and fixed["auto_recall"] == .8
    assert adaptive["mode"] == "adaptive_q80" and adaptive["auto_recall"] == 1


def test_quality_rejects_duplicate_pairs_and_exports_bounds():
    y = np.array([0, 0, 1, 1])
    with pytest.raises(ValueError, match="distinct"):
        quality(y, y, y, [1, 2, 3, 3])
    row = quality(y, 1 - y, y, np.arange(4))
    for key in ["balanced_loss", "recall_loss", "fpr_gain"]:
        assert row[key] == row[key + "_ci95_upper"] == 1


def test_paired_robustness_reports_prediction_consistency_and_loss():
    y = np.array([0, 0, 1, 1])
    clean = np.array([0, 1, 1, 0])
    degraded = np.array([0, 1, 0, 0])
    metrics = paired_robustness_metrics(clean, degraded, y)
    assert metrics["prediction_consistency"] == 0.75
    assert metrics["attack_recall_loss"] == 0.5
    assert metrics["balanced_accuracy_loss"] == 0.25
    assert metrics["fpr_increase"] == 0.0
    assert 0.25 <= metrics["balanced_accuracy_loss_ci95_upper"] <= 1.0


def test_numerical_additivity_is_computed():
    result = numerical_additivity(
        np.array([0.7, 0.3]),
        np.array([0.5, 0.5]),
        np.array([[0.1, 0.1], [-0.1, -0.1]], dtype=float),
    )
    assert "additivity_max_error" in result
    assert np.isfinite(result["additivity_rmse"])


def test_model_randomisation_and_correctness_metrics():
    original = np.array([[1.0, 0.0], [0.0, 1.0]])
    randomised = np.array([[1.0, 0.0], [1.0, 0.0]])
    metric = model_randomisation_cosine(original, randomised)
    assert 0.0 <= metric["model_randomisation_cosine"] <= 1.0

    reliability = explanation_reliability_by_correctness(
        np.array([True, False, True]),
        np.array([0.9, 0.2, 0.8]),
    )
    assert np.isclose(reliability["correct_mean"], 0.85)
    assert reliability["incorrect_mean"] == 0.2

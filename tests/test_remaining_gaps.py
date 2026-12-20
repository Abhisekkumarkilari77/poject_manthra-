import numpy as np
import pytest

from src.attacks.attack_evaluation import paired_robustness_metrics
from src.defense.risk_fusion import aurc, risk_evaluation_metrics
from src.defense.selective_gate import evaluate_selective_policy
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
    assert result["feasible"]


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

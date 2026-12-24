import numpy as np

from scripts.run_replacement_classifier import (
    _select_candidate,
    _threshold_for_fpr,
)


def test_threshold_selection_maximizes_recall_within_source_fpr_cap():
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.3, 0.4, 0.4, 0.7, 0.8, 0.9])

    threshold, metrics = _threshold_for_fpr(labels, probabilities, 0.0)

    assert threshold == 0.7
    assert metrics["fpr"] == 0.0
    assert metrics["attack_recall"] == 0.75
    assert metrics["fpr_cap_met"] is True


def test_candidate_selection_uses_ten_percent_source_cap_and_recall():
    candidates = [
        {
            "candidate_id": "higher_fpr",
            "fpr_cap": 0.05,
            "fpr_cap_met": True,
            "attack_recall": 1.0,
            "balanced_accuracy": 0.9,
            "macro_f1": 0.9,
            "fpr": 0.0,
        },
        {
            "candidate_id": "higher_recall",
            "fpr_cap": 0.10,
            "fpr_cap_met": True,
            "attack_recall": 0.9,
            "balanced_accuracy": 0.8,
            "macro_f1": 0.8,
            "fpr": 0.1,
        },
        {
            "candidate_id": "best_ten_percent",
            "fpr_cap": 0.10,
            "fpr_cap_met": True,
            "attack_recall": 0.95,
            "balanced_accuracy": 0.85,
            "macro_f1": 0.85,
            "fpr": 0.08,
        },
    ]

    assert _select_candidate(candidates)["candidate_id"] == "best_ten_percent"

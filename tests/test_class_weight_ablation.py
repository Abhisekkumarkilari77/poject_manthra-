import numpy as np

from scripts.run_e1_class_weight_ablation import _select_operating_point


def test_class_weight_selection_respects_source_validation_fpr_cap():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.8, 0.9])

    point, thresholds = _select_operating_point(labels, probabilities, "balanced")

    assert point["threshold"] == 0.5
    assert point["fpr"] <= 0.05
    assert len(thresholds) == 14

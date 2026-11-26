import json

import numpy as np
import pandas as pd
import pytest

from scripts.run_phase3_tree_comparison import (
    _annotate_frozen_rf_accuracy,
    _aggregate,
    _fit_candidate,
    _read_split_indices,
    _select_candidates,
    _threshold_sweep,
)


def test_frozen_split_manifest_reuses_samples_features_labels_and_roles(tmp_path):
    features = pd.DataFrame({"x": np.arange(6, dtype=float)})
    features.attrs["source_sample_ids"] = np.array([f"id-{i}" for i in range(6)])
    features.attrs["source_groups"] = np.array([10, 11, 12, 13, 14, 15])
    labels = np.array([0, 1, 0, 1, 0, 1])
    manifest = pd.DataFrame(
        {
            "sample_id": features.attrs["source_sample_ids"],
            "duplicate_group_hash": features.attrs["source_groups"],
            "label": labels,
            "seed": [11] * 6,
            "role": [
                "source_train",
                "source_train",
                "source_calibration",
                "source_calibration",
                "source_threshold_validation",
                "source_threshold_validation",
            ],
        }
    )
    path = tmp_path / "manifest.csv"
    manifest.to_csv(path, index=False)

    splits = _read_split_indices(path, features, labels, seed=11)

    assert splits["source_train"].tolist() == [0, 1]
    assert splits["source_calibration"].tolist() == [2, 3]
    assert splits["source_threshold_validation"].tolist() == [4, 5]

    with pytest.raises(RuntimeError, match="labels differ"):
        _read_split_indices(path, features, labels[::-1], seed=11)


def test_threshold_sweep_applies_fpr_cap_and_reports_accuracy_operating_point():
    y = np.array([0] * 100 + [1] * 100)
    probabilities = np.concatenate(
        [np.linspace(0.01, 0.4, 100), np.linspace(0.35, 0.99, 100)]
    )

    threshold, selected, table, cap_met, accuracy_threshold, accuracy = (
        _threshold_sweep(y, probabilities, 0.05)
    )

    assert cap_met
    assert selected["fpr"] <= 0.05
    assert selected["threshold"] == threshold
    assert accuracy_threshold is not None
    assert accuracy is not None
    assert table.loc[
        table["threshold"] == accuracy_threshold, "fpr"
    ].iloc[0] <= 0.05


def test_stable_selection_uses_macro_f1_but_reports_best_accuracy_separately():
    aggregate = pd.DataFrame(
        [
            {
                "experiment": "E1",
                "model_family": "ExtraTrees",
                "candidate": "ExtraTrees_balanced",
                "all_seed_fprs_within_cap": True,
                "mean_macro_f1": 0.84,
                "mean_attack_recall": 0.72,
                "mean_fpr": 0.04,
                "std_macro_f1": 0.01,
                "mean_accuracy_at_best_accuracy_threshold": 0.91,
            },
            {
                "experiment": "E1",
                "model_family": "HistGradientBoosting",
                "candidate": "HistGradientBoosting_balanced",
                "all_seed_fprs_within_cap": True,
                "mean_macro_f1": 0.82,
                "mean_attack_recall": 0.68,
                "mean_fpr": 0.03,
                "std_macro_f1": 0.02,
                "mean_accuracy_at_best_accuracy_threshold": 0.95,
            },
            {
                "experiment": "E1",
                "model_family": "RandomForest (frozen)",
                "candidate": "RandomForest_balanced",
                "all_seed_fprs_within_cap": True,
                "mean_macro_f1": 0.83,
                "mean_attack_recall": 0.70,
                "mean_fpr": 0.04,
                "std_macro_f1": 0.02,
                "mean_accuracy_at_best_accuracy_threshold": 0.92,
            },
        ]
    )

    selection = _select_candidates(aggregate, "E1")

    assert selection["models"]["ExtraTrees"] == "ExtraTrees_balanced"
    assert (
        selection["models"]["HistGradientBoosting"]
        == "HistGradientBoosting_balanced"
    )
    assert selection["overall"]["candidate"] == "ExtraTrees_balanced"
    assert (
        selection["best_accuracy_candidate"]["candidate"]
        == "HistGradientBoosting_balanced"
    )


def test_source_aggregate_appends_frozen_random_forest_rows():
    rows = [
        {
            "experiment": "E1",
            "model_family": "ExtraTrees",
            "candidate": "ExtraTrees_balanced",
            "seed": seed,
            "accuracy": 0.9,
            "accuracy_at_best_accuracy_threshold": 0.92,
            "macro_f1": 0.8,
            "attack_recall": 0.7,
            "fpr": 0.04,
        }
        for seed in (11, 22, 42)
    ]
    frozen = pd.DataFrame(
        [
            {
                "experiment": "E1",
                "class_weight_candidate": "balanced",
                "seed": seed,
                "accuracy": 0.89,
                "accuracy_at_best_accuracy_threshold": 0.91,
                "macro_f1": 0.79,
                "attack_recall": 0.69,
                "fpr": 0.03,
            }
            for seed in (11, 22, 42)
        ]
    )

    aggregate = _aggregate(rows, frozen, [11, 22, 42])

    assert len(aggregate) == 2
    random_forest = aggregate.loc[
        aggregate["model_family"] == "RandomForest (frozen)"
    ].iloc[0]
    assert random_forest["all_seed_fprs_within_cap"]
    assert np.isclose(random_forest["mean_accuracy_at_best_accuracy_threshold"], 0.91)


def test_frozen_rf_accuracy_threshold_is_recomputed_under_same_fpr_cap(tmp_path):
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()
    pd.DataFrame(
        {
            "threshold": [0.4, 0.5, 0.6],
            "accuracy": [0.90, 0.92, 0.94],
            "fpr": [0.02, 0.05, 0.08],
        }
    ).to_csv(metrics_dir / "E1_balanced_seed11_thresholds.csv", index=False)
    frozen = pd.DataFrame(
        {
            "experiment": ["E1"],
            "class_weight_candidate": ["balanced"],
            "seed": [11],
            "accuracy": [0.91],
        }
    )

    result = _annotate_frozen_rf_accuracy(frozen, tmp_path)

    assert result.loc[0, "accuracy_at_best_accuracy_threshold"] == 0.92


@pytest.mark.parametrize("family", ["ExtraTrees", "HistGradientBoosting"])
def test_candidate_fit_uses_source_partitions_and_saves_audit(tmp_path, family):
    rng = np.random.default_rng(42)
    labels = np.tile(np.array([0, 1], dtype=np.int64), 150)
    features = pd.DataFrame(
        {
            "signal": labels + rng.normal(0, 0.4, len(labels)),
            "noise": rng.normal(size=len(labels)),
        }
    )
    features.attrs["source_sample_ids"] = np.array(
        [f"sample-{index}" for index in range(len(features))]
    )
    features.attrs["source_groups"] = np.arange(len(features), dtype=np.uint64)
    splits = {
        "source_train": np.arange(0, 200),
        "source_calibration": np.arange(200, 250),
        "source_threshold_validation": np.arange(250, 300),
    }
    parameters = (
        {
            "n_estimators": 8,
            "max_depth": 4,
            "min_samples_leaf": 2,
            "max_features": "sqrt",
            "class_weight": None,
            "n_jobs": 1,
            "random_state": 11,
        }
        if family == "ExtraTrees"
        else {
            "learning_rate": 0.1,
            "max_iter": 5,
            "max_leaf_nodes": 7,
            "min_samples_leaf": 5,
            "l2_regularization": 1.0,
            "early_stopping": False,
            "class_weight": None,
            "random_state": 11,
        }
    )

    metrics = _fit_candidate(
        "E1",
        family,
        "unweighted",
        11,
        features,
        labels,
        splits,
        parameters,
        "isotonic",
        tmp_path,
    )

    assert metrics["experiment"] == "E1"
    assert metrics["model_family"] == family
    assert metrics["validation_fpr_cap"] == 0.05
    assert (tmp_path / "trained_models" / f"E1_{family}_unweighted_seed11.joblib").is_file()
    with open(metrics["source_audit_path"], encoding="utf-8") as file:
        audit = json.load(file)
    assert audit["passed"]
    assert {
        event["role"] for event in audit["events"]
    } <= {
        "source_train",
        "source_calibration",
        "source_val",
    }

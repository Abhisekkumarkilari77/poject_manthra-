import numpy as np
import pandas as pd
import pytest

from scripts.run_phase3_initial_models import (
    _candidate_parameters,
    _sample_metadata,
    _select_validation_candidate,
)


def test_candidate_parameters_only_change_weight_and_fixed_runtime():
    base = {
        "n_estimators": 200,
        "max_depth": 20,
        "min_samples_leaf": 2,
        "class_weight": "balanced",
        "random_state": 3,
    }

    params = _candidate_parameters(base, "unweighted", seed=11)

    assert params["class_weight"] is None
    assert params["n_estimators"] == base["n_estimators"]
    assert params["max_depth"] == base["max_depth"]
    assert params["min_samples_leaf"] == base["min_samples_leaf"]
    assert params["random_state"] == 11
    assert params["n_jobs"] == 1
    assert base["class_weight"] == "balanced"


def test_validation_selection_applies_fpr_cap_then_macro_f1():
    rows = [
        {
            "class_weight_candidate": "unweighted",
            "macro_f1": 0.91,
            "attack_recall": 0.9,
            "fpr": 0.051,
        },
        {
            "class_weight_candidate": "balanced",
            "macro_f1": 0.87,
            "attack_recall": 0.7,
            "fpr": 0.03,
        },
        {
            "class_weight_candidate": "balanced_subsample",
            "macro_f1": 0.88,
            "attack_recall": 0.8,
            "fpr": 0.05,
        },
    ]

    assert _select_validation_candidate(rows, 0.05) == "balanced_subsample"


def test_validation_selection_fails_if_no_candidate_meets_fpr_cap():
    with pytest.raises(RuntimeError, match="No Phase 3 candidate"):
        _select_validation_candidate(
            [{"class_weight_candidate": "balanced", "macro_f1": 0.8, "fpr": 0.1}],
            0.05,
        )


def test_sample_metadata_preserves_archive_row_identity():
    features = pd.DataFrame({"flow_duration_s": [1.0, 2.0]})
    features.attrs["source_sample_ids"] = np.array(["member.csv::row=7", "member.csv::row=9"])
    features.attrs["source_member_names"] = np.array(["member.csv", "member.csv"])
    features.attrs["source_row_numbers"] = np.array([7, 9], dtype=np.int64)
    features.attrs["source_groups"] = np.array([101, 202], dtype=np.uint64)

    metadata = _sample_metadata(features, "cic", "source_train")

    assert metadata["sample_id"].tolist() == ["member.csv::row=7", "member.csv::row=9"]
    assert metadata["archive_member"].tolist() == ["member.csv", "member.csv"]
    assert metadata["source_row_number"].tolist() == [7, 9]
    assert metadata["duplicate_group_hash"].tolist() == [101, 202]

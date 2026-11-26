import numpy as np
import pandas as pd

from scripts.run_phase3_stability import (
    _aggregate_source_results,
    _select_threshold,
    _three_way_group_split,
)


def test_three_way_split_is_disjoint_and_keeps_duplicate_groups_together():
    group_ids = np.repeat(np.arange(600, dtype=np.int64), 2)
    labels = np.repeat(np.arange(600, dtype=np.int64) % 2, 2)
    features = pd.DataFrame(
        {
            "feature_a": group_ids.astype(float),
            "feature_b": (group_ids % 7).astype(float),
        }
    )

    splits = _three_way_group_split(features, labels, group_ids, seed=11)

    assert set(splits) == {
        "source_train",
        "source_calibration",
        "source_threshold_validation",
    }
    assert sum(map(len, splits.values())) == len(features)
    split_groups = {
        role: set(group_ids[indices].tolist())
        for role, indices in splits.items()
    }
    assert not split_groups["source_train"] & split_groups["source_calibration"]
    assert not split_groups["source_train"] & split_groups["source_threshold_validation"]
    assert not split_groups["source_calibration"] & split_groups["source_threshold_validation"]
    assert all(len(indices) > 0 for indices in splits.values())


def test_threshold_selection_uses_validation_fpr_cap():
    y = np.array([0] * 100 + [1] * 100)
    probabilities = np.concatenate(
        [
            np.linspace(0.01, 0.45, 100),
            np.linspace(0.35, 0.99, 100),
        ]
    )

    threshold, metrics, table, cap_met = _select_threshold(
        y,
        probabilities,
        fpr_cap=0.05,
        objective="macro_f1",
    )

    assert cap_met
    assert metrics["fpr"] <= 0.05
    assert metrics["threshold"] == threshold
    assert len(table) == 91


def test_aggregate_requires_fpr_cap_in_every_seed(tmp_path):
    rows = []
    for candidate, fprs in (
        ("unweighted", [0.03, 0.04, 0.06]),
        ("balanced", [0.04, 0.04, 0.04]),
        ("balanced_subsample", [0.04, 0.04, 0.04]),
    ):
        for seed, fpr in zip((11, 22, 42), fprs):
            rows.append(
                {
                    "experiment": "E1",
                    "seed": seed,
                    "class_weight_candidate": candidate,
                    "macro_f1": 0.8 if candidate == "balanced" else 0.82,
                    "attack_recall": 0.7,
                    "fpr": fpr,
                }
            )

    selection = _aggregate_source_results(
        "E1",
        rows,
        [11, 22, 42],
        fpr_cap=0.05,
        output_dir=tmp_path,
    )

    assert selection["selected_candidate"] == "balanced_subsample"
    aggregate = pd.read_csv(tmp_path / "metrics" / "E1_source_stability_summary.csv")
    unweighted = aggregate.loc[
        aggregate["class_weight_candidate"] == "unweighted"
    ].iloc[0]
    assert not unweighted["all_seed_fprs_within_cap"]

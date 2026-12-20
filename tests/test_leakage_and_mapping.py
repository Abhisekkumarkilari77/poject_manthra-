"""Unit tests for Phase 4 & 8: Leakage controls (Gap 7) and semantic feature mapping (Gap 8)."""

import numpy as np
import pandas as pd
import pytest

from scripts.run_pair import load_harmonised_data
from src.data.feature_mapping import (
    harmonised_feature_columns,
    harmonise,
    load_mapping,
    make_labels,
    resolve_common_features,
)
from src.data.preprocessing import (
    apply_target,
    build_source,
    cross_split_duplicates,
    dedupe_with_labels,
    make_preprocessor,
    source_splits,
)
from src.data.synthetic import generate_synthetic_datasets
from src.utils.io import load_yaml
from src.utils.leakage import DataSplit, FrozenPipeline, LeakageError, require_source


def test_fit_after_freeze_raises():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "protocol": ["tcp", "udp", "tcp"]})
    y = np.array([0, 1, 0])
    s_train = DataSplit("src_train", "source_train", None, y, df)
    pipe = FrozenPipeline(make_preprocessor(["a"], ["protocol"])).fit(s_train).freeze()
    with pytest.raises(LeakageError):
        pipe.fit(s_train)


def test_transform_before_freeze_raises():
    df = pd.DataFrame({"a": [1.0, 2.0], "protocol": ["tcp", "udp"]})
    pipe = FrozenPipeline(make_preprocessor(["a"], ["protocol"]))
    with pytest.raises(LeakageError):
        pipe.transform(df)


def test_target_split_rejected():
    df = pd.DataFrame({"a": [1.0, 2.0]})
    t_split = DataSplit("tgt", "target_test", np.array([[1.0], [2.0]]), np.array([0, 1]), df)
    with pytest.raises(LeakageError):
        require_source(t_split, "calibration")


def test_source_calibration_split_allowed_for_calibration():
    split = DataSplit(
        "source_calibration",
        "source_calibration",
        np.array([[0.1], [0.9]]),
        np.array([0, 1]),
    )

    require_source(split, "probability_calibration")


def test_source_val_rejected_for_preprocessing_fit():
    df = pd.DataFrame({"a": [1.0, 2.0], "protocol": ["tcp", "udp"]})
    s_val = DataSplit("src_val", "source_val", None, np.array([0, 1]), df)
    pipe = FrozenPipeline(make_preprocessor(["a"], ["protocol"]))
    with pytest.raises(LeakageError):
        pipe.fit(s_val)


def test_same_columns_all_datasets():
    mp = load_mapping("configs/feature_mapping.yaml")
    feats = resolve_common_features(mp, ["cic", "unsw", "ton"], allow_unverified=True)
    raw = generate_synthetic_datasets(n_per_ds=120, seed=7)
    harm = {ds: harmonise(df, ds, mp, feats) for ds, df in raw.items()}
    cols = list(harm["cic"].columns)
    assert cols == list(harm["unsw"].columns) == list(harm["ton"].columns)
    for ds, df in raw.items():
        y = make_labels(df, ds, mp)
        assert set(np.unique(y)) <= {0, 1}


def test_extended_features_are_consistent_and_handle_zero_totals():
    mp = load_mapping("configs/feature_mapping.yaml")
    raw = pd.DataFrame(
        {
            "Flow Duration": [2_000_000, 0],
            "Total Fwd Packets": [3, 0],
            "Total Backward Packets": [1, 0],
        }
    )
    X = harmonise(
        raw,
        "cic",
        mp,
        ["flow_duration_s", "fwd_packets", "bwd_packets"],
        feature_set="extended",
    )

    assert X.loc[0, "total_packets"] == 4
    assert X.loc[0, "packet_asymmetry"] == 2
    assert X.loc[0, "forward_packet_ratio"] == pytest.approx(0.75)
    assert X.loc[0, "backward_packet_ratio"] == pytest.approx(0.25)
    assert X.loc[0, "log_duration"] == pytest.approx(np.log1p(2))
    assert X.loc[0, "log_total_packets"] == pytest.approx(np.log1p(4))
    assert X.loc[1, "log_duration"] == 0
    assert X.loc[1, "log_total_packets"] == 0
    assert pd.isna(X.loc[1, "forward_packet_ratio"])
    assert pd.isna(X.loc[1, "backward_packet_ratio"])
    assert not np.isinf(X.select_dtypes(include=[np.number])).any().any()


def test_unknown_feature_set_is_rejected():
    mp = load_mapping("configs/feature_mapping.yaml")
    raw = pd.DataFrame({"Flow Duration": [1]})
    with pytest.raises(ValueError, match="Unknown derived feature set"):
        harmonise(raw, "cic", mp, ["flow_duration_s"], feature_set="unknown")


def test_default_resolve_excludes_needs_verification():
    mp = load_mapping("configs/feature_mapping.yaml")
    feats = resolve_common_features(mp, ["cic", "unsw", "ton"], allow_unverified=False)
    for f in feats:
        assert "needs_verification" not in mp["common_features"][f]["status"].values()
        assert "incompatible" not in mp["common_features"][f]["status"].values()


def test_pairwise_features_preserve_verified_packet_contract_for_ton():
    mp = load_mapping("configs/feature_mapping.yaml")
    cic_unsw = resolve_common_features(mp, ["cic", "unsw"])
    cic_ton = resolve_common_features(mp, ["cic", "ton"])
    unsw_ton = resolve_common_features(mp, ["unsw", "ton"])

    assert cic_unsw == ["flow_duration_s", "fwd_packets", "bwd_packets"]
    assert cic_ton == ["flow_duration_s", "fwd_packets", "bwd_packets"]
    assert unsw_ton == ["flow_duration_s", "fwd_packets", "bwd_packets"]
    assert harmonised_feature_columns(cic_unsw) == [
        "flow_duration_s",
        "fwd_packets",
        "bwd_packets",
        "total_packets",
        "packet_rate",
        "fwd_bwd_pkt_ratio",
    ]
    assert harmonised_feature_columns(cic_ton) == [
        "flow_duration_s",
        "fwd_packets",
        "bwd_packets",
        "total_packets",
        "packet_rate",
        "fwd_bwd_pkt_ratio",
    ]
    assert harmonised_feature_columns(unsw_ton) == harmonised_feature_columns(cic_ton)


def test_pair_contract_cannot_be_widened_by_allow_unverified():
    mp = load_mapping("configs/feature_mapping.yaml")

    for pair in (["cic", "unsw"], ["cic", "ton"], ["unsw", "ton"]):
        assert resolve_common_features(mp, pair, allow_unverified=True) == [
            "flow_duration_s",
            "fwd_packets",
            "bwd_packets",
        ]


def test_harmonised_loader_keeps_unsw_train_and_test_members_separate(monkeypatch):
    import scripts.run_pair as pair_runner

    mapping = load_mapping("configs/feature_mapping.yaml")
    dataset_config = load_yaml("configs/dataset_config.yaml")
    dataset_config["datasets"]["unsw"]["source_archive_members"] = [
        "*UNSW_NB15_training-set.csv"
    ]
    dataset_config["datasets"]["unsw"]["target_archive_members"] = [
        "*UNSW_NB15_testing-set.csv"
    ]
    requested_members = []

    def fake_load_dataset(_path, **kwargs):
        requested_members.append(kwargs["members"])
        return pd.DataFrame(
            {
                "dur": [1.0, 2.0],
                "label": [0, 1],
                "attack_cat": ["Normal", "DoS"],
                "__source_member": ["member.csv", "member.csv"],
            }
        )

    monkeypatch.setattr(pair_runner, "load_dataset", fake_load_dataset)
    loaded = load_harmonised_data(
        ["unsw_train", "unsw_test"],
        {"max_rows_per_dataset": 10},
        dataset_config,
        mapping,
        features_by_dataset={
            "unsw_train": ["flow_duration_s"],
            "unsw_test": ["flow_duration_s"],
        },
        archive_members_by_dataset={
            "unsw_train": dataset_config["datasets"]["unsw"][
                "source_archive_members"
            ],
            "unsw_test": dataset_config["datasets"]["unsw"][
                "target_archive_members"
            ],
        },
        dataset_aliases={"unsw_train": "unsw", "unsw_test": "unsw"},
    )

    assert requested_members == [
        ["*UNSW_NB15_training-set.csv"],
        ["*UNSW_NB15_testing-set.csv"],
    ]
    assert loaded["unsw_train"][1].tolist() == [0, 1]
    assert loaded["unsw_test"][1].tolist() == [0, 1]


def test_grouped_source_split_keeps_groups_and_classes_separate():
    raw = pd.DataFrame({"value": np.repeat(np.arange(8), 20)})
    groups = pd.util.hash_pandas_object(raw, index=False).to_numpy()
    labels = np.tile(np.array([0, 1] * 10), 8)

    train_idx, val_idx = source_splits(
        raw, labels, seed=13, val_size=0.25, groups=groups
    )

    assert set(groups[train_idx]).isdisjoint(groups[val_idx])
    assert set(labels[train_idx]) == {0, 1}
    assert set(labels[val_idx]) == {0, 1}
    assert abs(len(val_idx) / len(labels) - 0.25) < 0.05
    assert cross_split_duplicates(
        raw.iloc[train_idx].reset_index(drop=True),
        raw.iloc[val_idx].reset_index(drop=True),
    ) == 0


def test_build_source_produces_frozen_pipeline():
    mp = load_mapping("configs/feature_mapping.yaml")
    feats = resolve_common_features(mp, ["cic", "unsw", "ton"], allow_unverified=True)
    raw = generate_synthetic_datasets(n_per_ds=200, seed=11)
    X = harmonise(raw["cic"], "cic", mp, feats)
    y = make_labels(raw["cic"], "cic", mp)
    cat_cols = ["protocol"]
    num_cols = [c for c in X.columns if c not in cat_cols]
    pipe, s_train, s_val = build_source(X, y, num_cols, cat_cols, seed=11, save_dir=None)
    assert pipe.is_frozen
    assert s_train.role == "source_train"
    assert s_val.role == "source_val"
    assert s_train.X.shape[1] == s_val.X.shape[1]


def test_target_evaluation_preserves_duplicate_feature_rows():
    source = pd.DataFrame({"duration": [0.0, 1.0, 2.0, 3.0]})
    source_y = np.array([0, 0, 1, 1])
    source_split = DataSplit("source", "source_train", None, source_y, source)
    pipe = FrozenPipeline(make_preprocessor(["duration"], [])).fit(source_split).freeze()

    target = pd.DataFrame({"duration": [1.0, 1.0, 2.0, 2.0]})
    target_y = np.array([0, 1, 1, 0])
    split = apply_target(pipe, target, target_y, tag="target")

    assert len(split.y) == 4
    assert split.y.tolist() == target_y.tolist()


def test_dedupe_keeps_same_features_with_conflicting_labels():
    features = pd.DataFrame({"duration": [1.0, 1.0, 1.0]})
    labels = np.array([0, 1, 1])

    reduced, reduced_labels = dedupe_with_labels(features, labels)

    assert len(reduced) == 2
    assert reduced_labels.tolist() == [0, 1]

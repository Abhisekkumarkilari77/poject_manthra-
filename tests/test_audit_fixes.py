"""Regression tests for audit fixes (Phases 1, 5, 7)."""

import numpy as np
import pandas as pd
import pytest

from src.attacks.query_budget import QueryBudget
from src.data.stratified_sampling import stratified_attack_sample
from src.data.validation import run_quality_checks
from src.defense.constraints import ConstraintValidator
from src.defense.risk_fusion import calibrate_weights_and_tau
from src.models.ensemble import StackingEnsemble
from src.models.random_forest import tune_rf
from src.utils.experiment_manifest import validate_manifest
from src.utils.leakage import DataSplit


def test_validate_manifest_allows_seed_zero():
    manifest = {
        "run_id": "abc123",
        "experiment": "E1",
        "seed": 0,
        "model_hash": "h1",
        "feature_mapping_hash": "h2",
        "configuration_hash": "h3",
        "source_split_hash": "h4",
        "archive_hashes": {"cic": "h5"},
        "software_versions": {"python": "3.11"},
        "hardware": {"cpu": "x86"},
        "git_commit": "deadbeef",
    }
    assert validate_manifest(manifest) == []


def test_query_budget_validate_raises_runtime_error():
    qb = QueryBudget(25)
    qb.attempted = 5
    qb.valid = 2
    qb.invalid = 2  # mismatch
    with pytest.raises(RuntimeError, match="Accounting mismatch"):
        qb.validate()


def test_quality_checks_ignores_source_row_number_for_duplicates(tmp_path):
    df = pd.DataFrame(
        {
            "flow_duration_s": [1.0, 1.0, 2.0],
            "Label": ["BENIGN", "BENIGN", "Attack"],
            "__source_file": ["a.csv", "a.csv", "a.csv"],
            "__source_member": ["m1.csv", "m1.csv", "m1.csv"],
            "__source_row_number": [0, 1, 2],
        }
    )
    rep = run_quality_checks(df, "Label", "test_ds", out_dir=tmp_path)
    assert rep["duplicate_rows"] == 1


def test_tune_rf_zero_iter_raises_value_error():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 4)).astype(np.float32)
    y = np.array([0, 1] * 10)
    s_tr = DataSplit("tr", "source_train", X, y)
    s_va = DataSplit("va", "source_val", X, y)
    with pytest.raises(ValueError, match="n_iter"):
        tune_rf(s_tr, s_va, n_iter=0)


def test_calibrate_weights_zero_active_raises_value_error():
    n = 10
    s_va = DataSplit("va", "source_val", np.zeros((n, 2), dtype=np.float32), np.zeros(n, dtype=int))
    with pytest.raises(ValueError, match="active"):
        calibrate_weights_and_tau(
            np.zeros(n), np.zeros(n), np.zeros(n),
            np.zeros(n, dtype=bool), np.ones(n, dtype=bool),
            s_va, active=(0, 0, 0),
        )


def test_ensemble_predict_returns_int_dtype():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 4)).astype(np.float32)
    y = np.array([0, 1] * 20)
    s_tr = DataSplit("tr", "source_train", X[:24], y[:24])
    s_va = DataSplit("va", "source_val", X[24:], y[24:])
    ens = StackingEnsemble(
        seed=42,
        rf_params={"n_estimators": 10, "max_depth": 4},
        et_params={"n_estimators": 10, "max_depth": 4},
        hgb_params={"max_iter": 10, "max_depth": 3},
    ).fit(s_tr, s_va)
    preds = ens.predict(X)
    assert np.issubdtype(preds.dtype, np.integer)


def test_stratified_sampling_backfills_when_benign_small():
    df = pd.DataFrame(
        {
            "Label": ["BENIGN"] * 5 + ["DoS"] * 30 + ["Scan"] * 30,
            "x": np.arange(65),
        }
    )
    sampled = stratified_attack_sample(
        df, label_col="Label", attack_cat_col=None, max_rows=50, min_attack_per_cat=10, seed=42
    )
    assert len(sampled) == 50


def test_constraint_validator_column_subset_optimization():
    cv = ConstraintValidator("configs/constraints.yaml")
    df = pd.DataFrame(
        {
            "flow_duration_s": np.array([1.0, -0.5], dtype=np.float32),
            "fwd_packets": np.array([10.0, 5.0], dtype=np.float32),
            "bwd_packets": np.array([5.0, 2.0], dtype=np.float32),
            "unrelated_col": ["a", "b"],
        }
    )
    V, hard = cv.score(df)
    assert hard.tolist() == [False, True]
    assert V[0] == 0.0
    assert V[1] > 0.0

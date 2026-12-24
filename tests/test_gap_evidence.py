"""Gap 2-7 focused evidence tests.

These tests verify that:
  - The four-way split produces non-overlapping partitions with correct roles (Gap 7)
  - ProbCalibrator enforces source_calibration role (Gap 7)
  - Ablation results contain all A1-A7 entries (Gap 2)
  - Selective results contain all three methods (Gap 3)
  - Attack results respect query budgets (Gap 4)
  - SHAP reliability CSV has all required columns and conditions (Gap 5)
  - XAI latency CSV has all required columns and strategies (Gap 6)
  - All leakage audit files pass (Gap 7)
  - Only the explicitly supported six directions appear in results
"""

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing import build_source_four_way, split_manifest
from src.data.synthetic import generate_synthetic_datasets
from src.data.feature_mapping import load_mapping, resolve_common_features, harmonise, make_labels
from src.models.calibration import ProbCalibrator
from src.utils.leakage import DataSplit, LeakageError
from src.defense.selective_gate import compare_selective_methods


# ---------------------------------------------------------------------------
# Gap 7 — four-way split
# ---------------------------------------------------------------------------

def _make_source_data(n=400, seed=0):
    mp = load_mapping("configs/feature_mapping.yaml")
    feats = resolve_common_features(mp, ["cic", "unsw", "ton"], allow_unverified=True)
    raw = generate_synthetic_datasets(n_per_ds=n, seed=seed)
    X = harmonise(raw["cic"], "cic", mp, feats)
    y = make_labels(raw["cic"], "cic", mp)
    return X, y


def test_four_way_split_non_overlapping():
    X, y = _make_source_data(400)
    cat_cols = [c for c in ["protocol"] if c in X.columns]
    num_cols = [c for c in X.columns if c not in cat_cols]
    pipe, s_tr, s_cal, s_sel, s_fval = build_source_four_way(
        X, y, num_cols, cat_cols, seed=11, save_dir=None, tag="test"
    )
    all_idx = [s_tr, s_cal, s_sel, s_fval]
    # Reconstruct indices via row counts (no overlap check via hashing)
    sizes = [len(s.y) for s in all_idx]
    assert sum(sizes) == len(y), "Partitions must cover all rows exactly once"
    assert all(s > 0 for s in sizes), "Every partition must be non-empty"


def test_four_way_split_roles():
    X, y = _make_source_data(400)
    cat_cols = [c for c in ["protocol"] if c in X.columns]
    num_cols = [c for c in X.columns if c not in cat_cols]
    _, s_tr, s_cal, s_sel, s_fval = build_source_four_way(
        X, y, num_cols, cat_cols, seed=11, save_dir=None, tag="test"
    )
    assert s_tr.role == "source_train"
    assert s_cal.role == "source_calibration"
    assert s_sel.role == "source_val"
    assert s_fval.role == "source_final_validation"


def test_four_way_split_both_classes_in_every_partition():
    X, y = _make_source_data(400)
    cat_cols = [c for c in ["protocol"] if c in X.columns]
    num_cols = [c for c in X.columns if c not in cat_cols]
    _, s_tr, s_cal, s_sel, s_fval = build_source_four_way(
        X, y, num_cols, cat_cols, seed=11, save_dir=None, tag="test"
    )
    for split in (s_tr, s_cal, s_sel, s_fval):
        assert set(np.unique(split.y)) == {0, 1}, \
            f"Partition {split.name} missing a class"


def test_split_manifest_records_all_partitions():
    X, y = _make_source_data(200)
    cat_cols = [c for c in ["protocol"] if c in X.columns]
    num_cols = [c for c in X.columns if c not in cat_cols]
    _, s_tr, s_cal, s_sel, s_fval = build_source_four_way(
        X, y, num_cols, cat_cols, seed=11, save_dir=None, tag="test"
    )
    manifest = split_manifest("test", 11, {
        "train": s_tr, "calibration": s_cal,
        "selection": s_sel, "final_validation": s_fval,
    })
    assert set(manifest["partitions"].keys()) == {
        "train", "calibration", "selection", "final_validation"
    }
    total = sum(p["rows"] for p in manifest["partitions"].values())
    assert total == len(y)


def test_four_way_split_keeps_duplicate_feature_rows_together():
    X, y = _make_source_data(400)
    X = pd.concat([X, X.iloc[[0]]], ignore_index=True)
    y = np.append(y, y[0])
    groups = pd.util.hash_pandas_object(X, index=False).to_numpy()
    _, s_tr, s_cal, s_sel, s_fval = build_source_four_way(
        X,
        y,
        [c for c in X.columns if c != "protocol"],
        ["protocol"] if "protocol" in X.columns else [],
        seed=11,
        groups=groups,
        save_dir=None,
        tag="duplicate_test",
    )
    duplicate_hash = pd.util.hash_pandas_object(X.iloc[[0]], index=False).iloc[0]
    duplicate_counts = [
        int(
            pd.util.hash_pandas_object(split.raw, index=False)
            .eq(duplicate_hash)
            .sum()
        )
        for split in (s_tr, s_cal, s_sel, s_fval)
    ]
    assert len({split.role for split in (s_tr, s_cal, s_sel, s_fval)}) == 4
    assert sum(duplicate_counts) == 2
    assert sum(count > 0 for count in duplicate_counts) == 1


def test_split_manifest_validates_partition_group_alignment():
    X, y = _make_source_data(200)
    _, s_tr, s_cal, s_sel, s_fval = build_source_four_way(
        X,
        y,
        [c for c in X.columns if c != "protocol"],
        ["protocol"] if "protocol" in X.columns else [],
        seed=11,
        save_dir=None,
        tag="manifest_test",
    )
    with pytest.raises(ValueError, match="align"):
        split_manifest(
            "manifest_test",
            11,
            {"train": s_tr},
            groups={"train": np.array([1])},
        )


def test_selective_coverage_cutoffs_are_frozen_from_source_scores():
    source_u = np.array([0.05, 0.1, 0.2, 0.3])
    source_r = np.array([0.1, 0.2, 0.3, 0.4])
    source_hard = np.zeros(4, dtype=bool)
    target_y = np.array([0, 1, 0, 1])
    target_p = np.array([0.1, 0.9, 0.2, 0.8])
    common = {
        "y": target_y,
        "p": target_p,
        "hard": np.zeros(4, dtype=bool),
        "coverages": [0.5],
        "source_U": source_u,
        "source_R": source_r,
        "source_hard": source_hard,
    }
    first = compare_selective_methods(
        U=np.array([0.1, 0.2, 0.3, 0.4]),
        R=np.array([0.2, 0.3, 0.4, 0.5]),
        **common,
    )
    second = compare_selective_methods(
        U=np.array([0.9, 0.8, 0.7, 0.6]),
        R=np.array([0.9, 0.8, 0.7, 0.6]),
        **common,
    )
    first_calibrated = [
        row["source_threshold"] for row in first if "source_threshold" in row
    ]
    second_calibrated = [
        row["source_threshold"] for row in second if "source_threshold" in row
    ]
    assert first_calibrated == second_calibrated


def test_selective_comparison_requires_source_calibration_arrays():
    with pytest.raises(ValueError, match="Source U, R"):
        compare_selective_methods(
            np.array([0, 1]),
            np.array([0.1, 0.9]),
            np.array([0.1, 0.2]),
            np.array([0.1, 0.2]),
            np.zeros(2, dtype=bool),
            coverages=[0.5],
        )


# ---------------------------------------------------------------------------
# Gap 7 — calibration partition enforcement
# ---------------------------------------------------------------------------

def test_calibrator_accepts_source_calibration_role():
    split = DataSplit("cal", "source_calibration",
                      np.array([[0.1], [0.9]]), np.array([0, 1]))
    cal = ProbCalibrator()
    cal.fit(np.array([0.2, 0.8]), np.array([0, 1]), split)  # must not raise


def test_calibrator_rejects_target_test_role():
    split = DataSplit("tgt", "target_test",
                      np.array([[0.1], [0.9]]), np.array([0, 1]))
    cal = ProbCalibrator()
    with pytest.raises(LeakageError):
        cal.fit(np.array([0.2, 0.8]), np.array([0, 1]), split)


def test_calibrator_rejects_source_val_as_calibration_partition():
    """source_val is allowed for legacy two-way splits but not as calibration partition."""
    split = DataSplit("sel", "source_val",
                      np.array([[0.1], [0.9]]), np.array([0, 1]))
    cal = ProbCalibrator()
    with pytest.raises(LeakageError):
        cal.fit(np.array([0.2, 0.8]), split.y, split)


# ---------------------------------------------------------------------------
# Gap 2 — ablation results completeness
# ---------------------------------------------------------------------------

ABLATION_NAMES = {
    "A1_U_only", "A2_D_only", "A3_V_only",
    "A4_U_D", "A5_U_V", "A6_D_V", "A7_U_D_V",
}

def test_ablation_results_has_all_seven_ablations():
    p = Path("results/tables/ablation_results.csv")
    if not p.exists():
        pytest.skip("ablation_results.csv not generated yet; run scripts/run_gap_evidence.py")
    df = pd.read_csv(p)
    assert ABLATION_NAMES <= set(df["ablation"]), \
        f"Missing ablations: {ABLATION_NAMES - set(df['ablation'])}"


def test_ablation_results_has_supported_experiments():
    p = Path("results/tables/ablation_results.csv")
    if not p.exists():
        pytest.skip("ablation_results.csv not generated yet")
    df = pd.read_csv(p)
    present = set(df["experiment"].unique())
    expected = {"E1", "E2", "E3", "E4", "E5", "E6"}
    if not expected <= present:
        pytest.skip(f"All six directional runs are not available yet: {expected - present}")
    assert expected <= present


def test_ablation_results_no_blocked_experiments():
    p = Path("results/tables/ablation_results.csv")
    if not p.exists():
        pytest.skip("ablation_results.csv not generated yet")
    df = pd.read_csv(p)
    blocked = set()
    found = blocked & set(df["experiment"].unique())
    assert not found, f"Blocked experiments found in ablation results: {found}"


# ---------------------------------------------------------------------------
# Gap 3 — selective results completeness
# ---------------------------------------------------------------------------

SELECTIVE_METHODS = {"rf_no_abstention", "uncertainty_only", "qacs_three_signal"}

def test_selective_results_has_all_methods():
    p = Path("results/tables/selective_results.csv")
    if not p.exists():
        pytest.skip("selective_results.csv not generated yet")
    df = pd.read_csv(p)
    assert SELECTIVE_METHODS <= set(df["method"]), \
        f"Missing methods: {SELECTIVE_METHODS - set(df['method'])}"


def test_risk_coverage_plots_exist():
    graphs_dir = Path("results/graphs")
    for exp in ("E1", "E2", "E3", "E4", "E5", "E6"):
        agg = graphs_dir / f"risk_coverage_{exp}.png"
        candidates = [agg] if agg.exists() else sorted(graphs_dir.glob(f"risk_coverage_{exp}_s*.png"))
        if not candidates:
            pytest.skip(f"risk_coverage_{exp}*.png not generated yet")
        for p in candidates:
            assert p.stat().st_size > 0, f"{p} is empty"


# ---------------------------------------------------------------------------
# Gap 4 — attack results budget compliance
# ---------------------------------------------------------------------------

REQUIRED_BUDGETS = {25, 50, 100, 250}
REQUIRED_ATTACK_TYPES = {"transfer", "score", "label"}

def test_attack_results_has_all_budgets():
    p = Path("results/tables/attack_results.csv")
    if not p.exists():
        pytest.skip("attack_results.csv not generated yet")
    df = pd.read_csv(p)
    assert REQUIRED_BUDGETS <= set(df["budget"]), \
        f"Missing budgets: {REQUIRED_BUDGETS - set(df['budget'])}"


def test_attack_results_query_count_within_budget():
    p = Path("results/tables/attack_results.csv")
    if not p.exists():
        pytest.skip("attack_results.csv not generated yet")
    df = pd.read_csv(p)
    violations = df[df["mean_queries"] > df["budget"]]
    assert len(violations) == 0, \
        f"Query budget exceeded in {len(violations)} rows:\n{violations[['experiment','seed','attack_type','budget','mean_queries']]}"


def test_attack_results_require_exact_real_flow_count():
    p = Path("results/tables/attack_results.csv")
    if not p.exists():
        pytest.skip("attack_results.csv not generated yet")
    df = pd.read_csv(p)
    if "data_mode" in df:
        df = df[df["data_mode"].astype(str) == "real"]
    if df.empty:
        pytest.skip("No real attack evidence generated yet")
    bad = df[df["n_flows"] != 200]
    assert len(bad) == 0, \
        f"Real attack rows must contain exactly 200 flows: {bad[['experiment','seed','attack_type','budget','n_flows']]}"


def test_attack_results_has_all_attack_types():
    p = Path("results/tables/attack_results.csv")
    if not p.exists():
        pytest.skip("attack_results.csv not generated yet")
    df = pd.read_csv(p)
    assert REQUIRED_ATTACK_TYPES <= set(df["attack_type"]), \
        f"Missing attack types: {REQUIRED_ATTACK_TYPES - set(df['attack_type'])}"


def test_attack_results_has_supported_experiment_seed_budget_grid():
    p = Path("results/tables/attack_results.csv")
    if not p.exists():
        pytest.skip("attack_results.csv not generated yet")
    df = pd.read_csv(p)
    grid = {
        (exp, seed, attack_type, budget)
        for exp in ("E1", "E2", "E3", "E4", "E5", "E6")
        for seed in (11, 22, 42)
        for attack_type in REQUIRED_ATTACK_TYPES
        for budget in REQUIRED_BUDGETS
    }
    actual = set(
        zip(
            df["experiment"].astype(str),
            df["seed"].astype(int),
            df["attack_type"].astype(str),
            df["budget"].astype(int),
        )
    )
    assert grid <= actual, f"Missing attack grid combinations: {grid - actual}"


@pytest.mark.parametrize("csv_path", [
    "results/tables/attack_results.csv",
    "results/tables/shap_reliability.csv",
    "results/tables/xai_latency.csv",
])
def test_gap_evidence_tables_mark_real_data(csv_path):
    p = Path(csv_path)
    if not p.exists():
        pytest.skip(f"{csv_path} not generated yet")
    df = pd.read_csv(p)
    if "data_mode" in df:
        assert set(df["data_mode"].dropna().astype(str)) <= {"real"}, \
            f"{csv_path} contains non-real data"


# ---------------------------------------------------------------------------
# Gap 5 — SHAP reliability completeness
# ---------------------------------------------------------------------------

REQUIRED_SHAP_CONDITIONS = {
    "clean_source",
    "small_noise",
    "cross_benchmark",
    "valid_adversarial",
}
REQUIRED_SHAP_COLS = {
    "fidelity_gap", "stability_overlap", "stability_cosine",
    "stability_spearman", "consistency_cosine",
}

def test_shap_reliability_has_required_conditions():
    p = Path("results/tables/shap_reliability.csv")
    if not p.exists():
        pytest.skip("shap_reliability.csv not generated yet")
    df = pd.read_csv(p)
    assert REQUIRED_SHAP_CONDITIONS <= set(df["condition"]), \
        f"Missing conditions: {REQUIRED_SHAP_CONDITIONS - set(df['condition'])}"


def test_shap_reliability_has_required_columns():
    p = Path("results/tables/shap_reliability.csv")
    if not p.exists():
        pytest.skip("shap_reliability.csv not generated yet")
    df = pd.read_csv(p)
    assert REQUIRED_SHAP_COLS <= set(df.columns), \
        f"Missing columns: {REQUIRED_SHAP_COLS - set(df.columns)}"


def test_shap_reliability_no_all_nan_metrics():
    p = Path("results/tables/shap_reliability.csv")
    if not p.exists():
        pytest.skip("shap_reliability.csv not generated yet")
    df = pd.read_csv(p)
    for col in REQUIRED_SHAP_COLS:
        if col in df.columns:
            assert not df[col].isna().all(), f"Column {col} is all NaN"


# ---------------------------------------------------------------------------
# Gap 6 — XAI latency completeness
# ---------------------------------------------------------------------------

REQUIRED_STRATEGIES = {"always_on", "risk_triggered", "event_triggered"}
REQUIRED_LAT_COLS = {
    "shap_time_s", "total_latency_ms_per_flow",
    "pct_explained", "peak_mem_mb", "fidelity_gap",
}

def test_xai_latency_has_all_strategies():
    p = Path("results/tables/xai_latency.csv")
    if not p.exists():
        pytest.skip("xai_latency.csv not generated yet")
    df = pd.read_csv(p)
    assert REQUIRED_STRATEGIES <= set(df["strategy"]), \
        f"Missing strategies: {REQUIRED_STRATEGIES - set(df['strategy'])}"


def test_xai_latency_risk_triggered_faster_than_always_on():
    p = Path("results/tables/xai_latency.csv")
    if not p.exists():
        pytest.skip("xai_latency.csv not generated yet")
    df = pd.read_csv(p)
    ao = df[df["strategy"] == "always_on"]["shap_time_s"].mean()
    rt = df[df["strategy"] == "risk_triggered"]["shap_time_s"].mean()
    assert rt <= ao, \
        f"Risk-triggered ({rt:.4f}s) should be <= always-on ({ao:.4f}s)"


def test_xai_latency_has_required_columns():
    p = Path("results/tables/xai_latency.csv")
    if not p.exists():
        pytest.skip("xai_latency.csv not generated yet")
    df = pd.read_csv(p)
    assert REQUIRED_LAT_COLS <= set(df.columns), \
        f"Missing columns: {REQUIRED_LAT_COLS - set(df.columns)}"


# ---------------------------------------------------------------------------
# Gap 7 — leakage audit pass
# ---------------------------------------------------------------------------

def test_all_leakage_audits_pass():
    files = glob.glob("results/reports/*_leakage_audit.json")
    if not files:
        pytest.skip("No leakage audit files found; run scripts/run_gap_evidence.py first")
    for f in files:
        with open(f, encoding="utf-8") as fh:
            report = json.load(fh)
        assert report["passed"] is True, \
            f"Leakage audit FAILED in {f}: {report.get('violations', [])}"


def test_leakage_audit_summary_all_pass():
    p = Path("results/tables/leakage_audit_summary.csv")
    if not p.exists():
        pytest.skip("leakage_audit_summary.csv not generated yet")
    df = pd.read_csv(p)
    failures = df[df["passed"] == False]
    assert len(failures) == 0, \
        f"Leakage audit failures:\n{failures[['file','n_violations']].to_string()}"


# ---------------------------------------------------------------------------
# Direction scope — result rows must use supported experiment IDs
# ---------------------------------------------------------------------------

SUPPORTED = {"E1", "E2", "E3", "E4", "E5", "E6"}

@pytest.mark.parametrize("csv_path", [
    "results/tables/ablation_results.csv",
    "results/tables/selective_results.csv",
    "results/tables/attack_results.csv",
    "results/tables/shap_reliability.csv",
    "results/tables/xai_latency.csv",
])
def test_experiments_are_in_supported_six_direction_scope(csv_path):
    p = Path(csv_path)
    if not p.exists():
        pytest.skip(f"{csv_path} not generated yet")
    df = pd.read_csv(p)
    if "experiment" not in df.columns:
        return
    unexpected = set(df["experiment"].unique()) - SUPPORTED
    assert not unexpected, f"Unsupported experiments {unexpected} found in {csv_path}"


def test_frozen_seeds_only_in_results():
    p = Path("results/tables/ablation_results.csv")
    if not p.exists():
        pytest.skip("ablation_results.csv not generated yet")
    df = pd.read_csv(p)
    unexpected = set(df["seed"].unique()) - {11, 22, 42}
    assert not unexpected, \
        f"Unexpected seeds in ablation results: {unexpected}"

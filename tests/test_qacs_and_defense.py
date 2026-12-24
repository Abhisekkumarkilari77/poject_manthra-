"""Unit tests for Phases 5, 6, 7 (Gaps 2 & 3): QACSIDS smoke, risk signals, and repeatability."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.data.feature_mapping import harmonise, load_mapping, make_labels, resolve_common_features
from src.data.preprocessing import apply_target, build_source
from src.data.synthetic import generate_synthetic_datasets
from src.defense.constraints import ConstraintValidator
from src.defense.domain_score import KNNDomainScore
from src.defense.risk_fusion import calibrate_weights_and_tau
from src.defense.selective_gate import evaluate_selective, risk_coverage_curve
from src.defense.uncertainty import uncertainty
from src.evaluation.metrics import classification_metrics
from src.models.calibration import ProbCalibrator
from src.qacs import QACSConfig, QACSIDS
from scripts.run_pair import analyze_thresholds, select_source_threshold
from src.utils.seed import set_seed


def _build_smoke_system(seed: int = 42):
    set_seed(seed)
    mp = load_mapping("configs/feature_mapping.yaml")
    feats = resolve_common_features(mp, ["cic", "unsw", "ton"], allow_unverified=True)
    raw = generate_synthetic_datasets(n_per_ds=400, seed=seed)
    Xs = harmonise(raw["cic"], "cic", mp, feats)
    ys = make_labels(raw["cic"], "cic", mp)
    cat_cols = ["protocol"]
    num_cols = [c for c in Xs.columns if c not in cat_cols]
    pipe, s_train, s_val = build_source(Xs, ys, num_cols, cat_cols, seed=seed, save_dir=None)

    rf = RandomForestClassifier(n_estimators=20, max_depth=8, random_state=seed).fit(s_train.X, s_train.y)
    cal = ProbCalibrator("isotonic").fit(rf.predict_proba(s_val.X)[:, 1], s_val.y, s_val, legacy=True)
    dom = KNNDomainScore(k=3, max_ref=200, seed=seed).fit(s_train, s_val)
    val_chk = ConstraintValidator("configs/constraints.yaml")

    p_val = cal.predict(rf.predict_proba(s_val.X)[:, 1])
    U_val = uncertainty(p_val)
    D_val = dom.score(s_val.X)
    V_val, hard_val = val_chk.score(s_val.raw)
    correct_val = (p_val >= 0.5).astype(int) == s_val.y
    rcal = calibrate_weights_and_tau(U_val, D_val, V_val, hard_val, correct_val, s_val, step=0.2)

    cfg = QACSConfig(weights=rcal["weights"], tau=rcal["tau"], tau_e=rcal["tau"])
    sys = QACSIDS(pipe, rf, cal, uncertainty, dom, val_chk, cfg)
    Xt = harmonise(raw["unsw"], "unsw", mp, feats)
    yt = make_labels(raw["unsw"], "unsw", mp)
    t_test = apply_target(pipe, Xt, yt, tag="unsw")
    return sys, t_test


def test_qacs_smoke_100_rows_and_hard_invalid_rule():
    sys, t_test = _build_smoke_system(seed=42)
    sample = t_test.raw.iloc[:100].copy()
    # Inject 5 hard-invalid rows (negative duration)
    sample.iloc[:5, sample.columns.get_loc("flow_duration_s")] = -1.0
    dec = sys.decide(sample)

    assert len(dec["p"]) == 100
    assert len(dec["accept"]) == 100
    assert dec["hard_invalid"][:5].all()
    assert not dec["accept"][:5].any()


def test_uncertainty_bounds():
    u = uncertainty(np.array([0.0, 0.25, 0.5, 0.75, 1.0]))
    assert np.all((u >= 0.0) & (u <= 1.0))
    assert np.isclose(u[2], 1.0, atol=1e-5)
    assert u[0] < 1e-4 and u[4] < 1e-4


def test_selective_gate_and_curve():
    y = np.array([0, 0, 1, 1, 0, 1])
    p = np.array([0.1, 0.45, 0.55, 0.9, 0.8, 0.2])
    R = np.array([0.1, 0.8, 0.7, 0.1, 0.9, 0.95])
    hard = np.array([False, False, False, False, False, True])
    cov, risk = risk_coverage_curve(y, p, R, hard)
    assert len(cov) == 5
    res = evaluate_selective(y, p, R, hard, tau=0.5)
    assert res["n_accepted"] == 2
    assert res["selective_risk"] == 0.0


def test_repeatability_same_seed():
    sys1, t1 = _build_smoke_system(seed=123)
    sys2, t2 = _build_smoke_system(seed=123)
    d1 = sys1.decide(t1.raw.iloc[:80])
    d2 = sys2.decide(t2.raw.iloc[:80])
    m1 = classification_metrics(t1.y[:80], d1["p"])
    m2 = classification_metrics(t2.y[:80], d2["p"])
    assert np.isclose(m1["macro_f1"], m2["macro_f1"], atol=1e-7)
    assert np.allclose(d1["R"], d2["R"], atol=1e-7)


def test_source_validation_threshold_maximizes_macro_f1():
    y_val = np.array([0, 0, 1, 1])
    p_val = np.array([0.1, 0.4, 0.45, 0.9])

    threshold = select_source_threshold(y_val, p_val)

    assert np.isclose(threshold, 0.45)


def test_source_threshold_respects_validation_fpr_cap():
    y_val = np.array([0, 0, 1, 1])
    p_val = np.array([0.1, 0.4, 0.45, 0.9])

    threshold = select_source_threshold(y_val, p_val, max_fpr=0.05)

    assert np.isclose(threshold, 0.45)


def test_threshold_analysis_reports_attack_tradeoffs():
    y_val = np.array([0, 0, 1, 1])
    p_val = np.array([0.1, 0.4, 0.45, 0.9])

    report = analyze_thresholds(y_val, p_val)
    row = report.loc[report["threshold"] == 0.4].iloc[0]

    assert len(report) == 14
    assert (row[["tn", "fp", "fn", "tp"]].astype(int).tolist()) == [1, 1, 0, 2]
    assert row["attack_recall"] == 1.0
    assert row["fpr"] == 0.5


def test_source_threshold_supports_candidates_through_099():
    # 19 benign <= 0.5, 1 benign at 0.97 -> threshold 0.98 needed for FPR <= 0.05
    y_val = np.array([0] * 20 + [1] * 2)
    p_val = np.array([0.1] * 19 + [0.97, 0.98, 0.99])

    threshold = select_source_threshold(y_val, p_val, max_fpr=0.05)

    assert np.isclose(threshold, 0.98)


def test_source_threshold_raises_when_no_threshold_satisfies_fpr_cap():
    import pytest

    # Benign probability 0.995 exceeds max candidate 0.99 -> FPR = 0.5 > 0.05
    y_val = np.array([0, 0, 1, 1])
    p_val = np.array([0.1, 0.995, 0.99, 0.99])

    with pytest.raises(ValueError, match="FPR cap"):
        select_source_threshold(y_val, p_val, max_fpr=0.05)


def test_threshold_selection_rejects_target_test_leakage():
    import pytest
    from src.utils.leakage import DataSplit, LeakageError, require_source

    t_test = DataSplit(
        "target", "target_test", np.zeros((4, 2), dtype=np.float32), np.array([0, 0, 1, 1])
    )
    with pytest.raises(LeakageError):
        require_source(t_test, "classification_threshold_selection")

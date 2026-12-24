"""Unit and integration tests for JCRS (Joint Gap 2 & Gap 3)."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.defense.joint_risk import (
    AdaptiveRiskGate,
    ConditionalRiskEstimator,
    ConformalRiskController,
    GroupDROFusion,
    MultiViewConsistencyEngine,
    PairwiseRankRiskModel,
    SpecialistVerifier,
    compute_feasibility_certificate,
    compute_joint_training_loss,
    optimize_exact_pareto,
    pairwise_ranking_loss,
)


def test_multiview_consistency_finite_and_bounded():
    rng = np.random.default_rng(11)
    X_ben = rng.normal(0.0, 1.0, size=(80, 6))
    X_cal = rng.normal(0.0, 1.0, size=(40, 6))
    y = np.array([0] * 60 + [1] * 20)
    clf = RandomForestClassifier(n_estimators=10, random_state=11).fit(X_ben, y)
    mv = MultiViewConsistencyEngine(random_state=11).fit(X_ben, X_cal, clf=clf)
    scores = mv.score(np.vstack([X_cal, rng.normal(3.0, 1.0, size=(20, 6))]))
    assert np.all(np.isfinite(scores))
    assert np.all((scores >= 0.0) & (scores <= 1.0))


def test_pairwise_ranking_loss_direction():
    err = np.array([1, 1, 0, 0])
    good_order = np.array([0.9, 0.8, 0.1, 0.2])
    bad_order = np.array([0.1, 0.2, 0.9, 0.8])
    assert pairwise_ranking_loss(good_order, err) < pairwise_ranking_loss(bad_order, err)


def test_conditional_risk_and_group_dro():
    rng = np.random.default_rng(22)
    X = rng.normal(size=(120, 4))
    yp = (rng.uniform(size=120) > 0.5).astype(int)
    yt = (rng.uniform(size=120) > 0.5).astype(int)
    groups = rng.integers(0, 3, size=120)

    est = ConditionalRiskEstimator(use_ranking=True, use_group_dro=True, random_state=22).fit(X, yp, yt, groups)
    r_err = est.predict_error_risk(X)
    r_fp = est.predict_fp_risk(X)
    r_fn = est.predict_fn_risk(X)
    assert np.all(np.isfinite(r_err)) and np.all(np.isfinite(r_fp)) and np.all(np.isfinite(r_fn))

    dro = GroupDROFusion().fit(X, (yp != yt).astype(int), groups)
    assert np.isclose(np.sum(dro.group_weights_), 1.0)


def test_adaptive_gate_fallback_on_bad_fusion():
    err = np.array([0, 0, 0, 1, 1, 1] * 10)
    r_single = np.array([0.1, 0.1, 0.2, 0.8, 0.9, 0.9] * 10)
    r_bad = 1.0 - r_single

    def aurc(e, r):
        o = np.argsort(r, kind="mergesort")
        return float(np.mean(np.cumsum(e[o]) / np.arange(1, len(e) + 1)))

    gate = AdaptiveRiskGate().fit(r_single, r_bad, err, aurc)
    assert gate.fallback_to_single_ is True
    assert np.allclose(gate.predict(r_single, r_bad), r_single)


def test_conformal_risk_pareto_and_feasibility_certificate():
    rng = np.random.default_rng(42)
    n = 100
    yt = np.array([0] * 50 + [1] * 50)
    yp = yt.copy()
    yp[:15] = 1  # 15 FPs -> 30% base FPR
    r_fn = rng.uniform(0.0, 0.4, size=n)
    r_fp = np.where((yt == 0) & (yp == 1), 0.9, 0.1)

    ctrl = ConformalRiskController(alpha_0=0.10, alpha_1=0.10).fit(r_fn[:60], r_fp[:60], yp[:60], yt[:60])
    elig = ctrl.eligibility_mask(r_fn, r_fp, yp)
    assert elig.dtype == bool and len(elig) == n

    cert_infeas = compute_feasibility_certificate(yt, yp, target_coverage=0.95, max_accepted_fpr=0.10)
    assert cert_infeas["oracle_feasible"] is False
    assert cert_infeas["blocking_constraint"] == "fpr_budget_exceeded"

    par = optimize_exact_pareto(np.where(yp == 1, r_fp, r_fn), yt, yp, min_coverage=0.80, max_fpr=0.10)
    assert par["feasible"] is True
    assert par["accepted_fpr"] <= 0.10

    # Target-label isolation check on SpecialistVerifier & joint loss
    sv = SpecialistVerifier(random_state=42).fit(rng.normal(size=(80, 4)), yt[:80], np.ones(80, dtype=bool))
    yp_out, acc_out = sv.verify(rng.normal(size=(20, 4)), yp[:20], np.zeros(20, dtype=bool))
    assert len(yp_out) == 20 and acc_out.dtype == bool

    jl = compute_joint_training_loss(r_fp, (yp != yt).astype(int), yt, yp, np.zeros(n, dtype=int))
    assert np.isfinite(jl["total"])

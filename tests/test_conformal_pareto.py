"""Unit tests for SplitConformalSelector and exact_pareto_search (Gap 3)."""

from __future__ import annotations

import numpy as np

from src.defense.conformal_pareto_policy import apply_conformal_pareto_policy
from src.defense.conformal_sets import SplitConformalSelector
from src.defense.pareto_optimizer import exact_pareto_search


def test_split_conformal_singleton_agreement() -> None:
    p = np.concatenate([np.full(20, 0.05), np.full(20, 0.95)])
    y = np.array([0] * 20 + [1] * 20)
    sc = SplitConformalSelector(alpha_0=0.10, alpha_1=0.10).fit(p, y)
    sets = sc.predict_sets(p, (p >= 0.5).astype(int))
    assert sets["singleton_agree"][0]
    assert sets["singleton_agree"][25]


def test_exact_pareto_matches_zero_recall_loss_and_infeasible_cert() -> None:
    rng = np.random.default_rng(42)
    y = np.array([0] * 100 + [1] * 100)
    yp = np.array([0] * 80 + [1] * 20 + [0] * 20 + [1] * 80)  # TP_base = 80, FP_base = 20
    # Give FPs high risk and TPs low risk
    risk = rng.uniform(0.0, 0.4, size=200)
    risk[80:100] = rng.uniform(0.7, 0.99, size=20)
    elig = np.ones(200, dtype=bool)

    res = exact_pareto_search(risk, y, yp, elig, min_coverage=0.80, max_fpr=0.10, require_zero_recall_loss=True)
    assert res["feasible"] is True
    assert res["accepted_fpr"] <= 0.10
    acc = apply_conformal_pareto_policy(risk, yp, res["tau_0"], res["tau_1"], elig)
    assert int(((y == 1) & (yp == 1) & acc).sum()) == 80

    # Impossible cap (0.0 FPR when all benign are actually FPs)
    res_inf = exact_pareto_search(np.zeros(200), y, yp, elig, min_coverage=0.95, max_fpr=0.01, require_zero_recall_loss=True)
    assert res_inf["feasible"] is False

"""Unit tests for Gaps 4 & 5 and drift monitoring."""

import numpy as np
import pytest

from src.attacks.attack_evaluation import (
    QueryCounter,
    active_controllable,
    bounds_from_source,
    is_valid_flow,
    recompute_derived,
)
from src.attacks.label_attack import label_only_attack
from src.attacks.score_attack import score_attack
from src.explainability.reliability import consistency, deletion_fidelity, stability
from src.monitoring.population_drift import WindowDriftMonitor, psi
from tests.test_qacs_and_defense import _build_smoke_system


def test_query_counter_enforces_budget():
    qc = QueryCounter(3)
    qc.spend(2)
    qc.spend(1)
    with pytest.raises(RuntimeError):
        qc.spend(1)


def test_label_and_score_attacks_respect_budget_and_constraints():
    sys, t_test = _build_smoke_system(seed=7)
    ctrl = active_controllable(t_test.raw.columns)
    bounds = bounds_from_source(t_test.raw, ctrl)
    x0 = t_test.raw.iloc[0]
    validator_fn = lambda df_row: is_valid_flow(sys.val, df_row)
    rng = np.random.default_rng(7)

    r_lbl = label_only_attack(sys, x0, ctrl, bounds, validator_fn, budget=25, rng=rng)
    r_scr = score_attack(sys, x0, ctrl, bounds, validator_fn, budget=25, rng=rng)
    assert r_lbl["queries"] <= 25
    assert r_scr["queries"] <= 25
    # valid + invalid == attempted (total budget slots consumed), not deployed queries
    lbl_acc = r_lbl["budget_accounting"]
    scr_acc = r_scr["budget_accounting"]
    assert lbl_acc["valid"] + lbl_acc["invalid"] == lbl_acc["attempted"]
    assert scr_acc["valid"] + scr_acc["invalid"] == scr_acc["attempted"]


def test_recompute_derived_preserves_rate_consistency():
    sys, t_test = _build_smoke_system(seed=7)
    df = t_test.raw.iloc[:10].copy()
    df["fwd_packets"] = df["fwd_packets"] + 3
    df = recompute_derived(df)
    V, hard = sys.val.score(df)
    assert not hard.any()
    assert np.all(V == 0.0)


def test_reliability_metrics_shapes_and_drift():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 6)).astype(np.float32)
    phi = rng.normal(size=(40, 6)).astype(np.float32)
    st = stability(phi, phi, k=3)
    assert np.isclose(st["overlap"], 1.0)
    assert np.isclose(st["cosine"], 1.0)
    c = consistency(X, phi, n_neighbors=3)
    assert -1.0 <= c <= 1.0

    class DummyRF:
        def predict_proba(self, arr):
            s = 1.0 / (1.0 + np.exp(-arr[:, 0]))
            return np.column_stack([1 - s, s])

    fid = deletion_fidelity(DummyRF(), X, phi, X.mean(axis=0), k=2, seed=0)
    assert "fidelity_gap" in fid

    assert psi(X[:, 0], X[:, 0]) < 1e-6
    mon = WindowDriftMonitor(X)
    rep = mon.evaluate(X + 3.0)
    assert rep["mean_psi"] > 0.1


def test_window_drift_rejects_mismatched_feature_dimensions():
    mon = WindowDriftMonitor(np.zeros((10, 2)), ["a", "b"])
    with pytest.raises(ValueError, match="matching columns"):
        mon.evaluate(np.zeros((5, 3)))

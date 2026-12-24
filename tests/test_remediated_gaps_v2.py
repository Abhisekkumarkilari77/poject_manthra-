"""Unit and non-regression tests for remediated_gaps_v2 (Phases 0-5)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

from scripts.remediate_gap2_fusion import collapsed_signals, compute_aurc, solve_simplex_weights
from scripts.remediate_gap3_selective import clopper_pearson_interval, ltt_calibrate_threshold, np_umbrella_threshold, operating_status, wilson_interval
from scripts.run_csv_gaps_completion import gap6_gate, gap7_gate
from src.defense.constraints import ConstraintValidator


def test_simplex_weight_constraints_and_dominance():
    rng = np.random.default_rng(11)
    y = rng.integers(0, 2, size=100)
    p1 = np.where(y == 1, 0.85, 0.15)
    p2 = rng.uniform(0.2, 0.8, size=100)
    p3 = np.full(100, 0.5)
    probs = np.column_stack([p1, p2, p3])
    w = solve_simplex_weights(probs, y, objective="brier")
    assert np.all(w >= -1e-9)
    assert np.isclose(np.sum(w), 1.0)
    brier_blend = float(np.mean((probs @ w - y) ** 2))
    brier_best_single = min(float(np.mean((probs[:, j] - y) ** 2)) for j in range(3))
    assert brier_blend <= brier_best_single + 1e-4


def test_clopper_pearson_and_wilson_edge_cases():
    lo0, hi0, lo1_0 = clopper_pearson_interval(0, 50, alpha=0.05)
    assert lo0 == 0.0 and lo1_0 == 0.0 and 0.0 < hi0 < 0.15
    lon, hin, _ = clopper_pearson_interval(50, 50, alpha=0.05)
    assert hin == 1.0 and lon > 0.90
    wlo, whi = wilson_interval(25, 50)
    clo, chi, _ = clopper_pearson_interval(25, 50)
    assert (chi - clo) >= (whi - wlo) - 1e-9


def test_np_umbrella_and_ltt_feasibility():
    _, status_small = np_umbrella_threshold(np.array([0.1, 0.2]), alpha=0.10, delta=0.05)
    assert status_small == "NP_SAMPLE_SIZE_INSUFFICIENT"
    lam, ok = ltt_calibrate_threshold(np.linspace(0.0, 1.0, 200), np.zeros(200), alpha=0.20, delta=0.05)
    assert ok is True and 0.0 <= lam <= 1.0


def test_baseline_snapshot_immutability():
    root = Path(__file__).resolve().parents[1]
    snap_path = root / "results" / "tables" / "remediated_gaps_v2" / "baseline_snapshot.json"
    if not snap_path.exists():
        return
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    base_dir = root / "results" / "final_gap_resolution_v9"
    for name, expected in snap.items():
        actual = hashlib.sha256((base_dir / name).read_bytes()).hexdigest()
        assert actual == expected, f"Baseline file mutated: {name}"


def test_ltt_returns_most_permissive_certified_threshold():
    risk = np.linspace(0.0, 1.0, 5000)
    lam, ok = ltt_calibrate_threshold(risk, np.zeros(5000), alpha=0.10)
    assert ok and lam == 1.0
    lam, ok = ltt_calibrate_threshold(risk, (risk > 0.8).astype(float), alpha=0.10)
    assert ok and 0.75 < lam < 0.9
    lam, ok = ltt_calibrate_threshold(risk, np.ones(5000), alpha=0.10)
    assert not ok and not (risk <= lam).any()


def test_np_umbrella_controls_the_binomial_tail():
    from scipy.stats import binom
    scores = np.arange(1, 101, dtype=float)
    tau, status = np_umbrella_threshold(scores, alpha=0.10, delta=0.05)
    k = int(tau)
    assert status == "OK"
    assert binom.sf(k - 1, 100, 0.90) <= 0.05 < binom.sf(k - 2, 100, 0.90)


def test_operating_status_names_the_blocking_reason():
    assert operating_status(False, True, 1.0, 0.0, 0.8, 0.1) == "ORACLE_INFEASIBLE"
    assert operating_status(True, False, 1.0, 0.0, 0.8, 0.1) == "SOURCE_NOT_CERTIFIED"
    assert operating_status(True, True, 0.5, 0.0, 0.8, 0.1) == "TARGET_LIMITS_MISSED"
    assert operating_status(True, True, 0.9, 0.05, 0.8, 0.1) == "LIMITS_MET"


def test_constant_signal_gains_nothing_from_row_order():
    errors = np.r_[np.zeros(5000), np.ones(5000)]
    assert abs(compute_aurc(errors, np.zeros(10000)) - 0.5) < 0.03
    assert collapsed_signals(np.column_stack([errors, np.zeros(10000)]), ["U", "V"]) == ["V"]


def test_validator_reports_rules_without_inputs():
    skipped = ConstraintValidator("configs/constraints.yaml").skipped_rules(
        ["flow_duration_s", "fwd_packets", "bwd_packets", "packet_rate"])
    assert set(skipped) == {"nonneg_bytes", "bytes_ge_packets", "known_protocol"}


def _runs():
    return [(e, s) for e in ("E1", "E2", "E3", "E4", "E5", "E6") for s in (11, 22, 42)]


def test_gap6_gate_uses_every_run_and_needs_fidelity():
    rows = pd.DataFrame([dict(experiment=e, seed=s, saving_pct=50.0, trigger_rate=0.2) for e, s in _runs()])
    assert gap6_gate(rows, fidelity_verified=True)["status"] == "filled"
    assert gap6_gate(rows)["status"] == "partially_filled"
    rows.loc[17, "saving_pct"] = 1.6
    gate = gap6_gate(rows, fidelity_verified=True)
    assert gate["status"] == "partially_filled" and gate["runs_below_minimum"] == ["E6_s42"]


def test_gap7_gate_is_derived_from_records():
    records = [dict(experiment=e, seed=s, run_id=f"{e}_s{s}", source_hash="a", target_hash="b",
                    leakage_passed=True, source_groups_disjoint=True) for e, s in _runs()]
    assert gap7_gate(records)["status"] == "partially_filled"
    assert gap7_gate(records[:-1])["status"] == "not_filled"
    records[3]["leakage_passed"] = False
    assert gap7_gate(records)["status"] == "not_filled"


def test_status_files_agree():
    root = Path(__file__).resolve().parents[1]
    v9 = root / "results/final_gap_resolution_v9/FINAL_GAP_COMPLETION_MATRIX.csv"
    v2 = root / "results/tables/remediated_gaps_v2/FINAL_GAP_COMPLETION_MATRIX_V2.csv"
    if v9.exists() and v2.exists():
        assert pd.read_csv(v9).status.tolist() == pd.read_csv(v2).new_status.tolist()

"""Protocol tests for the Gap 4 and Gap 6 runner. Synthetic data only."""
import json

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier

from scripts.run_phase_4_6 import add_noise, gate4, gate6, positive_class, reuse_explain
from src.defense.risk_fusion import calibrate_weights_and_tau
from src.evaluation.phase_gates import apply_phase_46
from src.utils.leakage import DataSplit

G4 = dict(conditions=["small_noise"], minimum_matched_pairs=200, margin=0.05, useful_clean_recall=0.5)
G6 = dict(minimum_saving=0.10, maximum_difference=1e-10)
RUNS = [(e, s) for e in ("E1", "E2", "E3", "E4", "E5", "E6") for s in (11, 22, 42)]


def _flows(n=2000):
    rng = np.random.default_rng(0)
    return pd.DataFrame(dict(flow_duration_s=rng.uniform(0.1, 5, n).astype(np.float32),
                             fwd_packets=rng.integers(1, 30, n).astype(np.float32),
                             bwd_packets=rng.integers(0, 30, n).astype(np.float32)))


def test_noise_keeps_flows_possible_and_recomputes_derived_features():
    clean = _flows()
    noisy = add_noise(clean, "combined_noise", 0.05, 0.1, np.random.default_rng(1))
    assert (noisy.fwd_packets >= 1).all()
    assert (noisy.bwd_packets[clean.bwd_packets == 0] == 0).all()
    assert (noisy.fwd_packets == noisy.fwd_packets.round()).all()
    np.testing.assert_allclose(noisy.total_packets, noisy.fwd_packets + noisy.bwd_packets)
    only_time = add_noise(clean, "small_noise", 0.05, 0.1, np.random.default_rng(1))
    assert (only_time.fwd_packets == clean.fwd_packets).all()


def test_swapped_trigger_arguments_would_change_the_policy():
    rng = np.random.default_rng(2)
    u, d, v = rng.random(500), rng.random(500), np.zeros(500)
    correct, hard = rng.random(500) > u * 0.5, np.zeros(500, bool)
    split = DataSplit("selection", "source_val", None, np.zeros(500))
    right = calibrate_weights_and_tau(u, d, v, hard=hard, correct=correct, s_val=split)
    wrong = calibrate_weights_and_tau(u, d, v, hard=correct, correct=hard, s_val=split)
    assert right["weights"][0] > 0 and right["tau"] > 0
    assert tuple(wrong["weights"]) == (0.0, 0.0, 1.0) and wrong["tau"] == 0.0


def test_reused_explanations_equal_direct_ones():
    rng = np.random.default_rng(3)
    x = rng.integers(0, 3, (60, 3)).astype(float)
    model = RandomForestClassifier(10, random_state=0).fit(x, x[:, 0] > 0)
    explainer = shap.TreeExplainer(model)
    reused, unique = reuse_explain(explainer, x)
    assert unique < len(x)
    np.testing.assert_allclose(positive_class(reused),
                               positive_class(explainer.shap_values(x, check_additivity=False)), atol=1e-12)


def test_gap4_gate_needs_every_run_within_the_margin():
    rows = [dict(experiment=e, seed=s, condition="small_noise", matched_pairs=500, clean_attack_recall=0.9,
                 balanced_loss_ci95_upper=0.01, recall_loss_ci95_upper=0.01, fpr_gain_ci95_upper=0.01)
            for e, s in RUNS]
    assert gate4(pd.DataFrame(rows), G4)["status"] == "filled"
    rows[4]["recall_loss_ci95_upper"] = 0.06
    assert gate4(pd.DataFrame(rows), G4)["status"] == "not_filled"
    assert gate4(pd.DataFrame(rows[:-1]), G4)["status"] == "blocked"


def test_gap6_gate_needs_every_run_and_exact_explanations():
    rows = [dict(experiment=e, seed=s, shap_saving=0.3, total_saving=0.2, max_shap_difference=0.0,
                 trigger_extra_saving=0.0, reuse_only_saving=0.3) for e, s in RUNS]
    assert gate6(pd.DataFrame(rows), G6)["status"] == "filled"
    rows[2]["total_saving"] = 0.05
    assert gate6(pd.DataFrame(rows), G6)["status"] == "not_filled"
    rows[2]["total_saving"], rows[0]["max_shap_difference"] = 0.2, 1e-3
    assert gate6(pd.DataFrame(rows), G6)["status"] == "not_filled"


def test_matrix_takes_rows_4_and_6_from_the_new_gates(tmp_path):
    matrix = pd.DataFrame(dict(gap=[4, 5, 6], status=["X", "Y", "Z"], evidence=["", "", ""]))
    assert apply_phase_46(matrix, tmp_path).equals(matrix)
    g4 = dict(status="not_filled", runs_with_useful_clean_recall=1,
              passing_by_condition=dict(small_noise=18, packet_noise=9, combined_noise=16))
    g6 = dict(status="filled", minimum_total_saving=0.158, mean_total_saving=0.6)
    (tmp_path / "gap4_gate.json").write_text(json.dumps(g4), encoding="utf-8")
    (tmp_path / "gap6_gate.json").write_text(json.dumps(g6), encoding="utf-8")
    assert apply_phase_46(matrix, tmp_path).status.tolist() == ["PARTIALLY FILLED", "Y", "FILLED"]

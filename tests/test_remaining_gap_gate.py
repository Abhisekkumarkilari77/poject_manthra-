import pandas as pd

from src.evaluation.remaining_gap_gate import (
    EXPERIMENTS,
    SEEDS,
    SUPPORTED_RUNS,
    evaluate_gap2,
    evaluate_gap3,
    evaluate_gap4,
    evaluate_gap5,
    evaluate_remaining_gaps,
)


def provenance(experiment, seed):
    return {
        "experiment": experiment,
        "seed": seed,
        "data_mode": "real",
        "leakage_passed": True,
        "leakage_audit_sha256": f"{seed:064x}",
        "run_id": f"{experiment}-seed-{seed}",
        "model_hash": f"model-{experiment}-{seed}",
        "feature_mapping_hash": "f" * 64,
    }


def test_remaining_gap_gate_blocks_missing_evidence():
    result = evaluate_remaining_gaps()
    assert set(result["status"]) == {"blocked"}
    assert set(result["gap"]) == {2, 3, 4, 5}


def test_gap2_requires_full_six_direction_method_matrix_and_paired_margin():
    rows = []
    methods = [
        "A1_U_only", "A2_D_only", "A3_V_only",
        "A4_U_D", "A5_U_V", "A6_D_V", "A7_U_D_V", "A8_equal_weight",
    ]
    for experiment, seed in sorted(SUPPORTED_RUNS):
        for method in methods:
            rows.append({
                **provenance(experiment, seed),
                "method": method,
                "aurc": 0.60 if method == "A7_U_D_V" else 0.80,
                "collapse": False,
                "source_groups_disjoint": True,
            })
    config = {
        "required_methods": methods,
        "fusion_method": "A7_U_D_V",
        "single_signal_methods": ["A1_U_only", "A2_D_only", "A3_V_only"],
        "improvement_fraction": 0.10,
        "require_disjoint_source_groups": True,
    }
    result = evaluate_gap2(pd.DataFrame(rows), config)
    assert result["status"] == "filled"
    assert result["paired_improvement_ci95_lower"] >= 0.10

    incomplete = pd.DataFrame(rows).drop(
        pd.DataFrame(rows).query("experiment == 'E6' and seed == 42 and method == 'A7_U_D_V'").index
    )
    assert evaluate_gap2(incomplete, config)["status"] == "blocked"


def test_gap3_checks_frozen_policy_matrix_at_each_direction_and_coverage():
    rows = []
    for experiment, seed in sorted(SUPPORTED_RUNS):
        identity = provenance(experiment, seed)
        rows.append({
            **identity, "method": "rf_no_abstention", "target_coverage": 1.0,
            "coverage": 1.0, "mode": "automatic", "source_threshold": float("nan"),
            "fpr_accepted": 0.04, "auto_recall": 0.6,
            "attack_recall_accepted": 0.6,
        })
        for coverage in (0.8, 0.95):
            for method, recall in (
                ("uncertainty_only", 0.55), ("qacs_three_signal", 0.60),
            ):
                rows.append({
                    **identity, "method": method, "target_coverage": coverage,
                    "coverage": coverage, "mode": "source_calibrated",
                    "source_threshold": 0.7, "fpr_accepted": 0.05,
                    "auto_recall": 0.6, "attack_recall_accepted": recall,
                })
    result = evaluate_gap3(pd.DataFrame(rows), {
        "coverages": [0.8, 0.95],
        "accepted_fpr_limits": [0.10, 0.15],
        "methods": {
            "automatic": "rf_no_abstention",
            "comparator": "uncertainty_only",
            "fusion": "qacs_three_signal",
        },
        "frozen_mode": "source_calibrated",
        "minimum_accepted_recall_gain": 0.0,
        "auto_recall_noninferiority_margin": 0.0,
    })
    assert result["status"] == "filled"
    assert result["coverage_gates_passed"] == [True, True]
    inconsistent = pd.DataFrame(rows).assign(accepted_tp=1, total_attacks=10)
    assert evaluate_gap3(inconsistent, {})["reason"] == "inconsistent automatic recall counts"


def test_gap5_requires_complete_independent_pair_and_reliability_matrices():
    pairs, reliability = [], []
    conditions = ("clean_source", "small_noise", "cross_benchmark", "valid_adversarial")
    for experiment, seed in sorted(SUPPORTED_RUNS):
        for condition in conditions:
            identity = provenance(experiment, seed)
            common = {**identity, "condition": condition}
            pairs.append({
                **common, "matched_pairs": 500, "independent_pairs": 500,
                "invalid_pair_count": 0, "condition_status": "complete",
            })
            reliability.append({
                **common, "additivity_rmse": 0.0001,
                "model_randomisation_cosine": 0.2,
                "correct_mean": 0.8, "incorrect_mean": 0.6,
            })
    result = evaluate_gap5(pd.DataFrame(pairs), pd.DataFrame(reliability), {
        "required_conditions": list(conditions),
        "minimum_independent_pairs_per_condition": 500,
        "maximum_additivity_rmse": 0.001,
        "maximum_randomisation_cosine": 0.50,
        "minimum_correctness_separation": 0.05,
        "correctness_conditions": ["cross_benchmark"],
    })
    assert result["status"] == "filled"

    wrong_counts = pd.DataFrame(reliability).assign(n_correct=400, n_incorrect=101)
    assert evaluate_gap5(pd.DataFrame(pairs), wrong_counts, {
        "required_conditions": list(conditions),
    })["reason"] == "SHAP correctness counts disagree with pairs"
    pairs.pop()
    assert evaluate_gap5(pd.DataFrame(pairs), pd.DataFrame(reliability), {
        "required_conditions": list(conditions),
        "minimum_independent_pairs_per_condition": 500,
        "maximum_additivity_rmse": 0.001,
        "maximum_randomisation_cosine": 0.50,
        "minimum_correctness_separation": 0.05,
        "correctness_conditions": ["cross_benchmark"],
    })["status"] == "blocked"


def test_gap4_requires_valid_paired_noise_rows_for_all_directions():
    rows = []
    for experiment, seed in sorted(SUPPORTED_RUNS):
        rows.append({
            **provenance(experiment, seed),
            "condition": "small_noise",
            "matched_pairs": 200,
            "paired": True,
            "valid_only": True,
            "balanced_loss": 0.02,
            "balanced_loss_ci95_upper": 0.03,
            "recall_loss": 0.03,
            "recall_loss_ci95_upper": 0.04,
            "fpr_gain": 0.01,
            "fpr_gain_ci95_upper": 0.02,
        })
    config = {
        "required_conditions": ["small_noise"],
        "minimum_matched_pairs": 200,
        "require_matched_pairs": True,
        "require_valid_only": True,
        "mild_noise_margin": {
            "balanced_accuracy_loss": 0.05,
            "recall_loss": 0.05,
            "fpr_increase": 0.05,
        },
    }
    assert evaluate_gap4(pd.DataFrame(rows), config)["status"] == "filled"
    rows[0]["valid_only"] = False
    assert evaluate_gap4(pd.DataFrame(rows), config)["status"] == "blocked"


def test_supported_matrix_is_all_directions_and_frozen_seeds():
    assert {(experiment, seed) for experiment in EXPERIMENTS for seed in SEEDS} == SUPPORTED_RUNS

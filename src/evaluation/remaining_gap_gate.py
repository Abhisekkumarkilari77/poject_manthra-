from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import yaml


DEFAULT_CONFIG = Path("configs/remaining_gaps.yaml")
EXPERIMENTS = ("E1", "E2", "E3", "E4", "E5", "E6")
SEEDS = (11, 22, 42)
SUPPORTED_RUNS = {(experiment, seed) for experiment in EXPERIMENTS for seed in SEEDS}
IDENTITY_COLUMNS = {
    "data_mode", "leakage_passed", "leakage_audit_sha256",
    "run_id", "model_hash", "feature_mapping_hash",
}


def _real_evidence(frame: pd.DataFrame) -> str | None:
    if frame is None or frame.empty:
        return "missing or empty evidence"
    missing_columns = ({"experiment", "seed"} | IDENTITY_COLUMNS) - set(frame.columns)
    if missing_columns:
        return "missing provenance columns: " + repr(sorted(missing_columns))
    if not frame["data_mode"].fillna("").eq("real").all():
        return "synthetic or unknown data_mode"
    if not frame["leakage_passed"].eq(True).all():
        return "leakage audit failure or missing attestation"
    hashes = frame["leakage_audit_sha256"].fillna("").astype(str).str.lower()
    if not hashes.str.fullmatch(r"[0-9a-f]{64}").all():
        return "missing or invalid leakage-audit SHA-256"
    for column in ("run_id", "model_hash", "feature_mapping_hash"):
        if frame[column].isna().any() or frame[column].astype(str).str.strip().eq("").any():
            return f"missing {column}"
    try:
        present = set(zip(frame["experiment"].astype(str), frame["seed"].astype(int)))
    except (TypeError, ValueError):
        return "invalid experiment/seed values"
    if present != SUPPORTED_RUNS:
        missing = SUPPORTED_RUNS - present
        extra = present - SUPPORTED_RUNS
        return f"incomplete or unexpected experiment/seed matrix: missing={sorted(missing)}, extra={sorted(extra)}"
    identities = frame.groupby(["experiment", "seed"], dropna=False)
    for _, rows in identities:
        if any(rows[column].nunique(dropna=False) != 1 for column in (
            "run_id", "model_hash", "feature_mapping_hash", "leakage_audit_sha256"
        )):
            return "inconsistent run provenance within an experiment/seed"
    if frame.groupby(["experiment", "seed"])["run_id"].first().nunique() != len(SUPPORTED_RUNS):
        return "run_id is reused across experiment/seed pairs"
    return None


def _cluster_bootstrap_lower_bound(
    values: pd.DataFrame,
    value_column: str,
    direction_column: str = "experiment",
    iterations: int = 10000,
) -> float:
    """Bootstrap directed benchmarks as clusters, retaining paired seeds within each."""
    clusters = [
        group[value_column].to_numpy(dtype=float)
        for _, group in values.groupby(direction_column, sort=True)
    ]
    if not clusters or any(not np.isfinite(cluster).all() for cluster in clusters):
        raise ValueError("Cluster bootstrap requires finite paired values in every direction.")
    rng = np.random.default_rng(2026)
    samples = rng.integers(0, len(clusters), size=(iterations, len(clusters)))
    means = np.empty(iterations, dtype=float)
    for index, selection in enumerate(samples):
        means[index] = np.concatenate([clusters[item] for item in selection]).mean()
    return float(np.quantile(means, 0.025))


def load_remaining_gap_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)["scientific_gates"]


def evaluate_gap2(
    risk_rows: pd.DataFrame,
    config: dict,
) -> dict:
    required = {
        "experiment", "seed", "method", "aurc", "collapse",
        "source_groups_disjoint",
    }
    missing = required - set(risk_rows.columns)
    if missing:
        return {"gap": 2, "status": "blocked", "reason": f"missing columns: {sorted(missing)}"}
    real_issue = _real_evidence(risk_rows)
    if real_issue:
        return {"gap": 2, "status": "blocked", "reason": real_issue}
    if config.get("require_disjoint_source_groups", True) and not risk_rows[
        "source_groups_disjoint"
    ].eq(True).all():
        return {"gap": 2, "status": "blocked", "reason": "source groups are not proven disjoint"}
    if "required_methods" in config:
        methods = set(config["required_methods"])
    else:
        methods = set(risk_rows["method"].astype(str))
    expected = {
        (experiment, seed, method)
        for experiment, seed in SUPPORTED_RUNS
        for method in methods
    }
    keys = list(zip(
        risk_rows["experiment"].astype(str),
        risk_rows["seed"].astype(int),
        risk_rows["method"].astype(str),
    ))
    if len(keys) != len(set(keys)) or set(keys) != expected:
        return {"gap": 2, "status": "blocked",
                "reason": "incomplete or duplicated method-by-direction-by-seed matrix"}

    values = risk_rows.copy()
    values["aurc"] = pd.to_numeric(values["aurc"], errors="coerce")
    if not np.isfinite(values["aurc"]).all() or not values["aurc"].between(0, 1).all():
        return {"gap": 2, "status": "blocked", "reason": "AURC values are invalid"}
    fusion_name = config.get("fusion_method", "A7_U_D_V")
    single_methods = config.get("single_signal_methods", ["A1_U_only", "A2_D_only", "A3_V_only"])
    matrix = values.pivot(index=["experiment", "seed"], columns="method", values="aurc")
    if fusion_name not in matrix or not set(single_methods) <= set(matrix.columns):
        return {"gap": 2, "status": "blocked", "reason": "missing fusion or single-signal controls"}
    fusion_values = matrix[fusion_name]
    control_values = matrix[single_methods].min(axis=1)
    if (control_values <= 0).any():
        return {"gap": 2, "status": "blocked", "reason": "single-signal AURC is non-positive"}
    paired_improvement = (control_values - fusion_values) / control_values
    paired_frame = paired_improvement.rename("improvement").reset_index()
    lower_bound = _cluster_bootstrap_lower_bound(paired_frame, "improvement")
    direction_improvements = paired_frame.groupby("experiment")["improvement"].mean()
    mean_improvement = float(paired_improvement.mean())
    fusion_rows = values[values["method"].eq(fusion_name)]
    fusion_collapse = not fusion_rows["collapse"].eq(False).all()
    passed = (
        lower_bound >= config["improvement_fraction"]
        and direction_improvements.ge(config["improvement_fraction"]).all()
        and not fusion_collapse
    )
    return {
        "gap": 2,
        "status": "filled" if passed else "not_filled",
        "improvement_fraction": mean_improvement,
        "paired_improvement_ci95_lower": lower_bound,
        "direction_improvements": direction_improvements.to_dict(),
        "control_aurc": float(control_values.mean()),
        "fusion_aurc": float(fusion_values.mean()),
        "risk_collapse": fusion_collapse,
    }


def evaluate_gap3(
    policy_rows: pd.DataFrame,
    config: dict,
) -> dict:
    required = {
        "experiment", "seed", "method", "target_coverage", "coverage",
        "mode", "source_threshold", "auto_recall", "attack_recall_accepted",
    }
    missing = required - set(policy_rows.columns)
    if "fpr_accepted" not in policy_rows.columns:
        missing.add("fpr_accepted")
    if missing:
        return {"gap": 3, "status": "blocked", "reason": f"missing columns: {sorted(missing)}"}
    real_issue = _real_evidence(policy_rows)
    if real_issue:
        return {"gap": 3, "status": "blocked", "reason": real_issue}
    if {"accepted_tp", "total_attacks"} <= set(policy_rows):
        tp = pd.to_numeric(policy_rows.accepted_tp, errors="coerce")
        attacks = pd.to_numeric(policy_rows.total_attacks, errors="coerce")
        reported = pd.to_numeric(policy_rows.auto_recall, errors="coerce")
        if (not attacks.gt(0).all() or not tp.between(0, attacks).all()
                or not np.allclose(tp / attacks, reported, rtol=1e-10, atol=1e-12)):
            return {"gap": 3, "status": "blocked", "reason": "inconsistent automatic recall counts"}

    method_cfg = config.get("methods", {})
    automatic_name = method_cfg.get("automatic", "rf_no_abstention")
    comparator_name = method_cfg.get("comparator", "uncertainty_only")
    fusion_name = method_cfg.get("fusion", "qacs_three_signal")
    required_rows = {
        (experiment, seed, automatic_name, 1.0)
        for experiment, seed in SUPPORTED_RUNS
    }
    required_rows |= {
        (experiment, seed, method, float(coverage))
        for experiment, seed in SUPPORTED_RUNS
        for method in (comparator_name, fusion_name)
        for coverage in config["coverages"]
    }
    actual_rows = list(zip(
        policy_rows["experiment"].astype(str),
        policy_rows["seed"].astype(int),
        policy_rows["method"].astype(str),
        pd.to_numeric(policy_rows["target_coverage"], errors="coerce"),
    ))
    if len(actual_rows) != len(set(actual_rows)) or not required_rows <= set(actual_rows):
        return {"gap": 3, "status": "blocked",
                "reason": "incomplete or duplicated frozen-policy matrix"}
    frozen_rows = policy_rows[policy_rows["method"].isin([comparator_name, fusion_name])]
    if not np.isfinite(pd.to_numeric(frozen_rows["source_threshold"], errors="coerce")).all():
        return {"gap": 3, "status": "blocked", "reason": "source-frozen thresholds are missing"}

    checks = []
    recall_gain_lower_bounds = []
    for coverage in config["coverages"]:
        limit = float(config["accepted_fpr_limits"][0 if coverage <= 0.85 else 1])
        at_coverage = policy_rows[
            pd.to_numeric(policy_rows["target_coverage"], errors="coerce").eq(float(coverage))
        ]
        fused = at_coverage[at_coverage["method"].eq(fusion_name)].set_index(["experiment", "seed"])
        automatic = policy_rows[
            policy_rows["method"].eq(automatic_name)
        ].set_index(["experiment", "seed"])
        comparator = at_coverage[at_coverage["method"].eq(comparator_name)].set_index(["experiment", "seed"])
        if not (set(fused.index) == set(automatic.index) == set(comparator.index) == SUPPORTED_RUNS):
            return {"gap": 3, "status": "blocked", "reason": "policy run pairing is incomplete"}
        correct_mode = fused["mode"].eq(config.get("frozen_mode", "source_calibrated")).all()
        fpr_ok = pd.to_numeric(fused["fpr_accepted"], errors="coerce").le(limit).all()
        auto_recall_ok = (
            pd.to_numeric(fused["auto_recall"], errors="coerce")
            >= pd.to_numeric(automatic["attack_recall_accepted"], errors="coerce")
            - float(config.get("auto_recall_noninferiority_margin", 0.0))
        ).all()
        accepted_gain = (
            pd.to_numeric(fused["attack_recall_accepted"], errors="coerce")
            - pd.to_numeric(comparator["attack_recall_accepted"], errors="coerce")
        )
        gain_frame = accepted_gain.rename("gain").reset_index()
        try:
            recall_gain_lower = _cluster_bootstrap_lower_bound(gain_frame, "gain")
        except ValueError:
            return {"gap": 3, "status": "blocked",
                    "reason": "accepted-recall comparison contains nonfinite paired values"}
        recall_gain_lower_bounds.append(recall_gain_lower)
        accepted_recall_ok = (
            recall_gain_lower >= float(config.get("minimum_accepted_recall_gain", 0.0))
        )
        comparator_mode = comparator["mode"].eq(
            config.get("frozen_mode", "source_calibrated")
        ).all()
        checks.append(bool(
            correct_mode and comparator_mode and fpr_ok and auto_recall_ok and accepted_recall_ok
        ))

    return {
        "gap": 3,
        "status": "filled" if all(checks) else "not_filled",
        "coverage_gates_passed": checks,
        "accepted_recall_gain_ci95_lower": recall_gain_lower_bounds,
    }


def evaluate_gap4(
    quality_rows: pd.DataFrame,
    config: dict,
) -> dict:
    required = {
        "experiment", "seed", "condition", "matched_pairs", "paired",
        "balanced_loss",
        "balanced_loss_ci95_upper",
        "recall_loss",
        "recall_loss_ci95_upper",
        "fpr_gain",
        "fpr_gain_ci95_upper",
        "valid_only",
    }
    missing = required - set(quality_rows.columns)
    if missing:
        return {"gap": 4, "status": "blocked", "reason": f"missing columns: {sorted(missing)}"}
    real_issue = _real_evidence(quality_rows)
    if real_issue:
        return {"gap": 4, "status": "blocked", "reason": real_issue}
    conditions = set(config.get("required_conditions", ["small_noise"]))
    expected = {(experiment, seed, condition) for experiment, seed in SUPPORTED_RUNS for condition in conditions}
    keys = list(zip(
        quality_rows["experiment"].astype(str),
        quality_rows["seed"].astype(int),
        quality_rows["condition"].astype(str),
    ))
    if len(keys) != len(set(keys)) or set(keys) != expected:
        return {"gap": 4, "status": "blocked",
                "reason": "incomplete or duplicated direction/seed/condition matrix"}
    if config.get("require_matched_pairs", True):
        if not quality_rows["paired"].eq(True).all():
            return {"gap": 4, "status": "blocked", "reason": "paired clean/degraded cohorts are not proven"}
        minimum_pairs = int(config.get("minimum_matched_pairs", 200))
        pair_counts = pd.to_numeric(quality_rows["matched_pairs"], errors="coerce")
        if not np.isfinite(pair_counts).all() or pair_counts.lt(minimum_pairs).any():
            return {"gap": 4, "status": "blocked", "reason": "insufficient matched robustness pairs"}

    margin = config["mild_noise_margin"]
    if config.get("require_valid_only", True):
        if not quality_rows["valid_only"].eq(True).all():
            return {"gap": 4, "status": "blocked",
                    "reason": "invalid or unverified perturbations are present"}
    valid = quality_rows
    if valid.empty:
        return {"gap": 4, "status": "blocked", "reason": "no valid perturbation evidence"}

    metric_values = valid[[
        "balanced_loss", "recall_loss", "fpr_gain",
        "balanced_loss_ci95_upper", "recall_loss_ci95_upper", "fpr_gain_ci95_upper"
    ]].apply(
        pd.to_numeric, errors="coerce"
    )
    if not np.isfinite(metric_values.to_numpy(dtype=float)).all():
        return {"gap": 4, "status": "blocked", "reason": "robustness metrics are nonfinite"}
    max_balanced_loss = float(metric_values["balanced_loss_ci95_upper"].max())
    max_recall_loss = float(metric_values["recall_loss_ci95_upper"].max())
    max_fpr_increase = float(metric_values["fpr_gain_ci95_upper"].max())
    passed = (
        max_balanced_loss <= margin["balanced_accuracy_loss"]
        and max_recall_loss <= margin["recall_loss"]
        and max_fpr_increase <= margin["fpr_increase"]
    )
    return {
        "gap": 4,
        "status": "filled" if passed else "not_filled",
        "max_balanced_loss": max_balanced_loss,
        "max_recall_loss": max_recall_loss,
        "max_fpr_increase": max_fpr_increase,
    }


def evaluate_gap5(
    pair_rows: pd.DataFrame,
    reliability_rows: pd.DataFrame,
    config: dict,
) -> dict:
    required_pairs = {
        "experiment", "seed", "condition", "matched_pairs", "independent_pairs",
        "invalid_pair_count",
        "condition_status",
    }
    required_reliability = {
        "experiment", "seed", "condition",
        "additivity_rmse",
        "model_randomisation_cosine",
        "correct_mean",
        "incorrect_mean",
    }
    missing_pairs = required_pairs - set(pair_rows.columns)
    missing_reliability = required_reliability - set(reliability_rows.columns)
    if missing_pairs or missing_reliability:
        return {
            "gap": 5,
            "status": "blocked",
            "reason": (
                f"missing pair columns: {sorted(missing_pairs)}; "
                f"missing reliability columns: {sorted(missing_reliability)}"
            ),
        }
    real_issue = _real_evidence(pair_rows)
    if real_issue:
        return {"gap": 5, "status": "blocked", "reason": real_issue}

    reliability_issue = _real_evidence(reliability_rows)
    if reliability_issue:
        return {"gap": 5, "status": "blocked",
                "reason": "reliability evidence " + reliability_issue}
    conditions = set(config["required_conditions"])
    expected = {(experiment, seed, condition)
                for experiment, seed in SUPPORTED_RUNS for condition in conditions}
    pair_keys = list(zip(pair_rows.experiment.astype(str), pair_rows.seed.astype(int),
                         pair_rows.condition.astype(str)))
    rel_keys = list(zip(reliability_rows.experiment.astype(str),
                        reliability_rows.seed.astype(int),
                        reliability_rows.condition.astype(str)))
    if (len(pair_keys) != len(set(pair_keys)) or set(pair_keys) != expected
            or len(rel_keys) != len(set(rel_keys)) or set(rel_keys) != expected):
        return {"gap": 5, "status": "blocked",
                "reason": "incomplete or duplicated direction/seed/condition matrix"}
    identity = ["run_id", "model_hash", "feature_mapping_hash", "leakage_audit_sha256"]
    aligned = pair_rows[["experiment", "seed", "condition", *identity]].merge(
        reliability_rows[["experiment", "seed", "condition", *identity]],
        on=["experiment", "seed", "condition"], suffixes=("_pair", "_reliability"),
        validate="one_to_one",
    )
    if any(not aligned[f"{column}_pair"].eq(aligned[f"{column}_reliability"]).all()
           for column in identity):
        return {"gap": 5, "status": "blocked", "reason": "pair/reliability lineage mismatch"}
    pair_rows = pair_rows.copy()
    pair_counts = pd.to_numeric(pair_rows["independent_pairs"], errors="coerce")
    matched = pd.to_numeric(pair_rows["matched_pairs"], errors="coerce")
    if not pair_counts.between(0, matched).all():
        return {"gap": 5, "status": "blocked", "reason": "invalid independent pair count"}
    if {"n_correct", "n_incorrect"} <= set(reliability_rows):
        keys = ["experiment", "seed", "condition"]
        classes = reliability_rows.set_index(keys)[["n_correct", "n_incorrect"]].apply(
            pd.to_numeric, errors="coerce"
        )
        expected_counts = pair_rows.assign(matched=matched).set_index(keys).matched
        if (not classes.ge(0).all().all()
                or not classes.sum(axis=1).eq(expected_counts.reindex(classes.index)).all()):
            return {"gap": 5, "status": "blocked", "reason": "SHAP correctness counts disagree with pairs"}
    counts = pair_rows.assign(usable_pairs=pair_counts).groupby("condition")["usable_pairs"].min()
    minimum = int(
        config["minimum_independent_pairs_per_condition"]
        if "minimum_independent_pairs_per_condition" in config
        else config["minimum_matched_pairs_per_condition"]
    )
    condition_ok = bool(
        counts.reindex(sorted(conditions)).ge(minimum).all()
        and pd.to_numeric(pair_rows["matched_pairs"], errors="coerce").ge(minimum).all()
        and pair_rows["condition_status"].eq("complete").all()
        and pd.to_numeric(pair_rows["invalid_pair_count"], errors="coerce").eq(0).all()
    )
    additivity_values = pd.to_numeric(reliability_rows["additivity_rmse"], errors="coerce")
    randomisation_values = pd.to_numeric(
        reliability_rows["model_randomisation_cosine"], errors="coerce"
    )
    correct_values = pd.to_numeric(reliability_rows["correct_mean"], errors="coerce")
    incorrect_values = pd.to_numeric(reliability_rows["incorrect_mean"], errors="coerce")
    if not all(np.isfinite(values).all() for values in (
        additivity_values, randomisation_values
    )):
        return {"gap": 5, "status": "blocked", "reason": "SHAP reliability metrics are nonfinite"}
    additivity_ok = bool(
        additivity_values.max() <= config["maximum_additivity_rmse"]
    )
    randomisation_ok = bool(
        randomisation_values.max() <= config["maximum_randomisation_cosine"]
    )
    correctness_rows = reliability_rows[
        reliability_rows["condition"].isin(config.get(
            "correctness_conditions", config["required_conditions"]
        ))
    ]
    correctness_ok = bool(
        len(correctness_rows) == len(SUPPORTED_RUNS) * len(config.get(
            "correctness_conditions", config["required_conditions"]
        ))
        and np.isfinite(pd.to_numeric(correctness_rows["correct_mean"], errors="coerce")).all()
        and np.isfinite(pd.to_numeric(correctness_rows["incorrect_mean"], errors="coerce")).all()
        and pd.to_numeric(correctness_rows["correct_mean"], errors="coerce").between(0, 1).all()
        and pd.to_numeric(correctness_rows["incorrect_mean"], errors="coerce").between(0, 1).all()
        and (
            pd.to_numeric(correctness_rows["correct_mean"], errors="coerce")
            - pd.to_numeric(correctness_rows["incorrect_mean"], errors="coerce")
        ).ge(float(config.get("minimum_correctness_separation", 0.0))).all()
    )

    passed = condition_ok and additivity_ok and randomisation_ok and correctness_ok
    return {
        "gap": 5,
        "status": "filled" if passed else "not_filled",
        "condition_counts": counts.to_dict(),
        "condition_ok": condition_ok,
        "additivity_ok": additivity_ok,
        "randomisation_ok": randomisation_ok,
        "correct_incorrect_reported": correctness_ok,
    }


def evaluate_remaining_gaps(
    risk_rows: pd.DataFrame | None = None,
    policy_rows: pd.DataFrame | None = None,
    quality_rows: pd.DataFrame | None = None,
    pair_rows: pd.DataFrame | None = None,
    reliability_rows: pd.DataFrame | None = None,
    config_path: str | Path = DEFAULT_CONFIG,
) -> pd.DataFrame:
    config = load_remaining_gap_config(config_path)
    empty = pd.DataFrame()
    rows = [
        evaluate_gap2(risk_rows if risk_rows is not None else empty, config["gap2"]),
        evaluate_gap3(policy_rows if policy_rows is not None else empty, config["gap3"]),
        evaluate_gap4(quality_rows if quality_rows is not None else empty, config["gap4"]),
        evaluate_gap5(
            pair_rows if pair_rows is not None else empty,
            reliability_rows if reliability_rows is not None else empty,
            config["gap5"],
        ),
    ]
    return pd.DataFrame(rows)

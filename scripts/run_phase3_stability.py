"""Run source-only multi-seed Phase 3 Random Forest stability experiments."""

import argparse
import copy
import importlib.metadata
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_pair import (  # noqa: E402
    baseline_rf_parameters,
    load_harmonised_data,
)
from scripts.run_phase3_initial_models import (  # noqa: E402
    BASELINE_REFERENCE_IDS,
    CLASS_WEIGHT_CANDIDATES,
    _archive_preflight,
    _candidate_parameters,
    _log,
    _metric_row,
    _save_dataset_inventory,
    _write_csv,
    _write_json,
)
from src.data.feature_mapping import (  # noqa: E402
    harmonised_feature_columns,
    load_mapping,
    resolve_common_features,
)
from src.data.preprocessing import make_preprocessor, source_splits  # noqa: E402
from src.models.calibration import ProbCalibrator  # noqa: E402
from src.utils.io import git_commit_hash, load_json, load_yaml  # noqa: E402
from src.utils.leakage import (  # noqa: E402
    DataSplit,
    FrozenPipeline,
    audit,
    leakage_report,
    reset_audit,
    require_source,
)

EXPERIMENTS = {
    "E1": {
        "source_role": "cic",
        "target_role": "unsw_test",
        "source_dataset": "cic",
        "target_dataset": "unsw",
    },
    "E2": {
        "source_role": "unsw_train",
        "target_role": "cic",
        "source_dataset": "unsw",
        "target_dataset": "cic",
    },
}
FIXED_SAMPLE_SEED = 11
SOURCE_TRAIN_FRACTION = 0.8
CALIBRATION_FRACTION_OF_HOLDOUT = 0.5


def _role_members(role: str, dataset_config: dict) -> list[str]:
    dataset = dataset_config["datasets"]["unsw" if role.startswith("unsw") else "cic"]
    if role == "unsw_train":
        return list(dataset["source_archive_members"])
    if role == "unsw_test":
        return list(dataset["target_archive_members"])
    return list(dataset["archive_members"])


def _load_role(
    role: str,
    dataset_key: str,
    dataset_config: dict,
    experiment_config: dict,
    mapping: dict,
) -> tuple[pd.DataFrame, np.ndarray, pd.Series | None]:
    members = _role_members(role, dataset_config)
    features = resolve_common_features(mapping, ["cic", "unsw"])
    expected_features = ["flow_duration_s", "fwd_packets", "bwd_packets"]
    if features != expected_features:
        raise RuntimeError(
            "The verified CIC/UNSW common primitive features changed: "
            f"expected {expected_features}, got {features}."
        )
    run_cfg = copy.deepcopy(experiment_config)
    run_cfg["test_size_within"] = 0.0
    loaded = load_harmonised_data(
        [role],
        run_cfg,
        dataset_config,
        mapping,
        seed=FIXED_SAMPLE_SEED,
        feature_set="legacy",
        features_by_dataset={role: features},
        archive_members_by_dataset={role: members},
        dataset_aliases={role: dataset_key},
        include_source_row=True,
        write_sampling_report=False,
    )[role]
    X, y, categories = loaded
    columns = harmonised_feature_columns(features, "legacy")
    X = X.loc[:, columns].copy()
    if X.attrs.get("source_sample_ids") is None:
        raise RuntimeError(f"Original archive row identifiers are missing for {role}.")
    groups = pd.util.hash_pandas_object(X, index=False).to_numpy()
    X.attrs["source_groups"] = groups
    y = np.asarray(y, dtype=np.int64)
    if not set(np.unique(y)).issubset({0, 1}) or set(np.unique(y)) != {0, 1}:
        raise ValueError(f"{role} must contain both binary classes for training/evaluation.")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError(f"{role} harmonized features contain non-finite values.")
    return X, y, categories


def _three_way_group_split(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    seed: int,
) -> dict[str, np.ndarray]:
    train_idx, holdout_idx = source_splits(
        X,
        y,
        seed=seed,
        val_size=1.0 - SOURCE_TRAIN_FRACTION,
        groups=groups,
    )
    holdout_groups = np.asarray(groups)[holdout_idx]
    holdout_X = X.iloc[holdout_idx].reset_index(drop=True)
    holdout_y = np.asarray(y)[holdout_idx]
    calibration_local, validation_local = source_splits(
        holdout_X,
        holdout_y,
        seed=seed + 10_000,
        val_size=1.0 - CALIBRATION_FRACTION_OF_HOLDOUT,
        groups=holdout_groups,
    )
    calibration_idx = holdout_idx[calibration_local]
    validation_idx = holdout_idx[validation_local]
    splits = {
        "source_train": np.asarray(train_idx, dtype=np.int64),
        "source_calibration": np.asarray(calibration_idx, dtype=np.int64),
        "source_threshold_validation": np.asarray(validation_idx, dtype=np.int64),
    }
    all_indices = np.concatenate(list(splits.values()))
    if len(all_indices) != len(X) or len(np.unique(all_indices)) != len(X):
        raise RuntimeError("Three-way source split is not a full disjoint partition.")
    group_sets = {
        name: set(np.asarray(groups)[indices].tolist())
        for name, indices in splits.items()
    }
    if (
        group_sets["source_train"] & group_sets["source_calibration"]
        or group_sets["source_train"] & group_sets["source_threshold_validation"]
        or group_sets["source_calibration"] & group_sets["source_threshold_validation"]
    ):
        raise RuntimeError("Duplicate-feature groups crossed source partitions.")
    for name, indices in splits.items():
        if set(np.unique(np.asarray(y)[indices])) != {0, 1}:
            raise RuntimeError(f"{name} does not contain both binary classes.")
    return splits


def _source_split_manifest(
    experiment: str,
    seed: int,
    X: pd.DataFrame,
    y: np.ndarray,
    splits: dict[str, np.ndarray],
) -> pd.DataFrame:
    sample_ids = X.attrs["source_sample_ids"]
    members = X.attrs["source_member_names"]
    source_rows = X.attrs["source_row_numbers"]
    groups = X.attrs["source_groups"]
    roles = np.repeat("unassigned", len(X)).astype(object)
    for role, indices in splits.items():
        roles[indices] = role
    if np.any(roles == "unassigned"):
        raise RuntimeError("At least one source sample lacks a split assignment.")
    return pd.DataFrame(
        {
            "experiment": experiment,
            "seed": int(seed),
            "sample_index": np.arange(len(X), dtype=np.int64),
            "sample_id": sample_ids,
            "archive_member": members,
            "source_row_number": source_rows,
            "duplicate_group_hash": groups,
            "role": roles,
            "label": np.asarray(y, dtype=np.int64),
        }
    )


def _grouping_diagnostic(
    experiment: str, X: pd.DataFrame, y: np.ndarray, dataset_key: str
) -> dict:
    members = np.asarray(X.attrs["source_member_names"], dtype=str)
    distinct_members = np.unique(members)
    row = {
        "experiment": experiment,
        "dataset": dataset_key,
        "grouping": "archive_member_capture_day",
        "unique_groups": int(len(distinct_members)),
        "feasible": False,
        "train_rows": 0,
        "validation_rows": 0,
        "train_groups": 0,
        "validation_groups": 0,
        "error": "",
    }
    if len(distinct_members) < 2:
        row["error"] = "Only one configured archive member; group holdout is not feasible."
        return row
    try:
        train_idx, validation_idx = source_splits(
            X,
            y,
            seed=11,
            val_size=0.2,
            groups=members,
        )
        row.update(
            {
                "feasible": True,
                "train_rows": int(len(train_idx)),
                "validation_rows": int(len(validation_idx)),
                "train_groups": int(len(np.unique(members[train_idx]))),
                "validation_groups": int(len(np.unique(members[validation_idx]))),
                "train_attack_rate": float(np.mean(y[train_idx])),
                "validation_attack_rate": float(np.mean(y[validation_idx])),
            }
        )
    except ValueError as exc:
        row["error"] = str(exc)
    return row


def _select_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    fpr_cap: float,
    objective: str,
) -> tuple[float, dict, pd.DataFrame, bool]:
    rows = []
    for threshold in np.round(np.arange(0.05, 0.951, 0.01), 2):
        metrics, _ = _metric_row(y_true, probabilities, float(threshold))
        metrics["threshold"] = float(threshold)
        rows.append(metrics)
    table = pd.DataFrame(rows)
    eligible = table.loc[table["fpr"] <= float(fpr_cap)].copy()
    if objective not in {"macro_f1", "attack_recall"}:
        raise ValueError(f"Unsupported source threshold objective: {objective}")
    if len(eligible):
        score_column = "macro_f1" if objective == "macro_f1" else "attack_recall"
        eligible["threshold_distance"] = (eligible["threshold"] - 0.5).abs()
        selected = eligible.sort_values(
            [score_column, "threshold_distance", "threshold"],
            ascending=[False, True, True],
            kind="stable",
        ).iloc[0]
        cap_met = True
    else:
        score_column = "macro_f1" if objective == "macro_f1" else "attack_recall"
        table["threshold_distance"] = (table["threshold"] - 0.5).abs()
        selected = table.sort_values(
            ["fpr", score_column, "threshold_distance", "threshold"],
            ascending=[True, False, True, True],
            kind="stable",
        ).iloc[0]
        cap_met = False
    return float(selected["threshold"]), selected.to_dict(), table, cap_met


def _fit_candidate(
    experiment: str,
    seed: int,
    candidate: str,
    X: pd.DataFrame,
    y: np.ndarray,
    splits: dict[str, np.ndarray],
    parameters: dict,
    calibration_method: str,
    fpr_cap: float,
    threshold_objective: str,
    output_dir: Path,
) -> dict:
    train_idx = splits["source_train"]
    calibration_idx = splits["source_calibration"]
    validation_idx = splits["source_threshold_validation"]
    role_names = {
        "source_train": "source_train",
        "source_calibration": "source_calibration",
        "source_threshold_validation": "source_val",
    }
    data_splits = {}
    for key, indices in splits.items():
        raw = X.iloc[indices].reset_index(drop=True)
        data_splits[key] = DataSplit(
            name=f"{experiment}_{key}_seed{seed}",
            role=role_names[key],
            X=None,
            y=np.asarray(y)[indices],
            raw=raw,
        )

    reset_audit()
    preprocessor = FrozenPipeline(
        make_preprocessor(list(X.columns), [])
    ).fit(data_splits["source_train"]).freeze()
    transformed = {
        key: preprocessor.transform(split.raw)
        for key, split in data_splits.items()
    }
    model_splits = {
        key: DataSplit(
            name=split.name,
            role=role_names[key],
            X=transformed[key],
            y=split.y,
            raw=split.raw,
        )
        for key, split in data_splits.items()
    }

    classifier = RandomForestClassifier(**parameters)
    require_source(model_splits["source_train"], "random_forest_fit")
    training_started = time.perf_counter()
    classifier.fit(
        model_splits["source_train"].X,
        model_splits["source_train"].y,
    )
    model_training_seconds = time.perf_counter() - training_started

    calibration_split = model_splits["source_calibration"]
    calibration_probabilities = classifier.predict_proba(calibration_split.X)[:, 1]
    calibrator = ProbCalibrator(method=calibration_method).fit(
        calibration_probabilities,
        calibration_split.y,
        calibration_split,
    )
    threshold_split = model_splits["source_threshold_validation"]
    raw_validation_probabilities = classifier.predict_proba(threshold_split.X)[:, 1]
    calibrated_validation_probabilities = calibrator.predict(
        raw_validation_probabilities
    )
    require_source(threshold_split, "threshold_selection")
    selected_threshold, operating_point, threshold_table, fpr_cap_met = (
        _select_threshold(
            threshold_split.y,
            calibrated_validation_probabilities,
            fpr_cap,
            threshold_objective,
        )
    )
    validation_metrics, validation_classes = _metric_row(
        threshold_split.y,
        calibrated_validation_probabilities,
        selected_threshold,
    )
    validation_metrics.update(
        {
            "experiment": experiment,
            "seed": int(seed),
            "class_weight_candidate": candidate,
            "source_train_rows": int(len(train_idx)),
            "source_calibration_rows": int(len(calibration_idx)),
            "source_threshold_validation_rows": int(len(validation_idx)),
            "validation_fpr_cap": float(fpr_cap),
            "validation_fpr_cap_met": bool(fpr_cap_met),
            "threshold_objective": threshold_objective,
            "calibration_method": calibration_method,
            "model_training_seconds": float(model_training_seconds),
        }
    )

    prefix = f"{experiment}_{candidate}_seed{seed}"
    metric_dir = output_dir / "metrics"
    prediction_dir = output_dir / "predictions"
    model_dir = output_dir / "trained_models"
    config_dir = output_dir / "training_configs"
    audit_dir = output_dir / "leakage_audits"
    for path in (metric_dir, prediction_dir, model_dir, config_dir, audit_dir):
        path.mkdir(parents=True, exist_ok=True)

    class_frame = pd.DataFrame(validation_classes.tolist())
    class_frame.insert(0, "class_weight_candidate", candidate)
    class_frame.insert(0, "experiment", experiment)
    class_frame.insert(0, "cohort", "source_threshold_validation")
    _write_csv(class_frame, metric_dir / f"{prefix}_source_per_class.csv")
    threshold_table.insert(0, "class_weight_candidate", candidate)
    threshold_table.insert(0, "experiment", experiment)
    threshold_table.insert(0, "seed", int(seed))
    _write_csv(threshold_table, metric_dir / f"{prefix}_thresholds.csv")

    source_ids = X.attrs["source_sample_ids"]
    for key, probabilities, raw_probabilities in (
        (
            "source_calibration",
            calibrator.predict(
                classifier.predict_proba(model_splits["source_calibration"].X)[:, 1]
            ),
            calibration_probabilities,
        ),
        (
            "source_threshold_validation",
            calibrated_validation_probabilities,
            raw_validation_probabilities,
        ),
    ):
        indices = splits[key]
        split_y = np.asarray(y)[indices]
        output = pd.DataFrame(
            {
                "sample_id": source_ids[indices],
                "actual_label": split_y,
                "raw_attack_probability": raw_probabilities,
                "calibrated_attack_probability": probabilities,
                "predicted_label": (probabilities >= selected_threshold).astype(int),
                "threshold": selected_threshold,
            }
        )
        _write_csv(output, prediction_dir / f"{prefix}_{key}.csv")

    source_audit_path = audit_dir / f"{prefix}_source_audit.json"
    if not leakage_report(source_audit_path):
        raise RuntimeError(f"Source-only leakage audit failed for {prefix}.")
    model_path = model_dir / f"{prefix}.joblib"
    bundle = {
        "preprocessor": preprocessor,
        "classifier": classifier,
        "calibrator": calibrator,
        "threshold": selected_threshold,
        "class_weight_candidate": candidate,
        "experiment": experiment,
        "seed": int(seed),
        "feature_columns": list(X.columns),
    }
    joblib.dump(bundle, model_path, compress=3)
    config = {
        "status": "trained_source_selected",
        "experiment": experiment,
        "source": EXPERIMENTS[experiment]["source_dataset"],
        "target": EXPERIMENTS[experiment]["target_dataset"],
        "seed": int(seed),
        "sample_seed": FIXED_SAMPLE_SEED,
        "class_weight_candidate": candidate,
        "model_parameters": parameters,
        "feature_columns": list(X.columns),
        "base_common_features": ["flow_duration_s", "fwd_packets", "bwd_packets"],
        "split_rows": {
            name: int(len(indices)) for name, indices in splits.items()
        },
        "split_strategy": (
            "80/10/10 source-train/source-calibration/source-threshold-validation; "
            "duplicate-feature-group disjoint"
        ),
        "preprocessor_fit_role": "source_train",
        "calibrator_fit_role": "source_calibration",
        "threshold_selection_role": "source_val",
        "threshold": selected_threshold,
        "threshold_objective": threshold_objective,
        "source_fpr_cap": float(fpr_cap),
        "source_fpr_cap_met": bool(fpr_cap_met),
        "calibration_method": calibration_method,
        "validation_metrics": validation_metrics,
        "model_training_seconds": float(model_training_seconds),
        "model_artifact": str(model_path.resolve()),
        "source_leakage_audit": str(source_audit_path.resolve()),
        "target_labels_used_for_selection": False,
        "target_data_used_before_source_selection": False,
        "dataset_archives_extracted_or_modified": False,
        "git_commit": git_commit_hash(),
    }
    _write_json(config, config_dir / f"{prefix}.json")
    validation_metrics["model_path"] = str(model_path.resolve())
    validation_metrics["source_audit_path"] = str(source_audit_path.resolve())
    validation_metrics["config_path"] = str(
        (config_dir / f"{prefix}.json").resolve()
    )
    return validation_metrics


def _aggregate_source_results(
    experiment: str,
    rows: list[dict],
    seeds: list[int],
    fpr_cap: float,
    output_dir: Path,
) -> dict:
    frame = pd.DataFrame(rows)
    subset = frame.loc[frame["experiment"] == experiment].copy()
    aggregate_rows = []
    for candidate in CLASS_WEIGHT_CANDIDATES:
        current = subset.loc[subset["class_weight_candidate"] == candidate]
        complete = set(current["seed"].astype(int)) == set(seeds)
        aggregate_rows.append(
            {
                "experiment": experiment,
                "class_weight_candidate": candidate,
                "seed_count": int(current["seed"].nunique()),
                "all_seeds_present": bool(complete),
                "mean_macro_f1": float(current["macro_f1"].mean()),
                "std_macro_f1": float(current["macro_f1"].std(ddof=1))
                if len(current) > 1
                else 0.0,
                "mean_attack_recall": float(current["attack_recall"].mean()),
                "std_attack_recall": float(current["attack_recall"].std(ddof=1))
                if len(current) > 1
                else 0.0,
                "mean_fpr": float(current["fpr"].mean()),
                "std_fpr": float(current["fpr"].std(ddof=1))
                if len(current) > 1
                else 0.0,
                "all_seed_fprs_within_cap": bool(
                    complete and (current["fpr"] <= float(fpr_cap)).all()
                ),
                "seed_fpr_values": json.dumps(
                    {
                        str(int(row.seed)): float(row.fpr)
                        for row in current.itertuples()
                    },
                    sort_keys=True,
                ),
            }
        )
    aggregate = pd.DataFrame(aggregate_rows)
    stable = aggregate.loc[aggregate["all_seed_fprs_within_cap"]]
    if len(stable):
        selected = stable.sort_values(
            [
                "mean_macro_f1",
                "mean_attack_recall",
                "mean_fpr",
                "std_macro_f1",
            ],
            ascending=[False, False, True, True],
            kind="stable",
        ).iloc[0]
        selection_status = "selected_stable_source_candidate"
        selected_candidate = str(selected["class_weight_candidate"])
    else:
        selection_status = "no_candidate_met_fpr_cap_for_every_seed"
        selected_candidate = None
    aggregate["selected"] = (
        aggregate["class_weight_candidate"] == selected_candidate
        if selected_candidate
        else False
    )
    _write_csv(
        aggregate,
        output_dir / "metrics" / f"{experiment}_source_stability_summary.csv",
    )
    return {
        "experiment": experiment,
        "status": selection_status,
        "selected_candidate": selected_candidate,
        "selection_rule": (
            "Require source-threshold-validation FPR <= cap in every seed; "
            "maximize mean Macro-F1; tie-break by mean attack recall, lower mean FPR, "
            "then lower Macro-F1 standard deviation."
        ),
        "fpr_cap": float(fpr_cap),
        "seed_count": int(len(seeds)),
        "aggregates": aggregate.to_dict(orient="records"),
    }


def _evaluate_selected_target(
    experiment: str,
    selected_candidate: str,
    seed: int,
    target_data: tuple[pd.DataFrame, np.ndarray, pd.Series | None],
    output_dir: Path,
) -> dict:
    target_X, target_y, target_categories = target_data
    prefix = f"{experiment}_{selected_candidate}_seed{seed}"
    config_path = output_dir / "training_configs" / f"{prefix}.json"
    config = load_json(config_path)
    bundle = joblib.load(config["model_artifact"])
    inference_started = time.perf_counter()
    transformed = bundle["preprocessor"].transform(target_X)
    raw_probabilities = bundle["classifier"].predict_proba(transformed)[:, 1]
    probabilities = bundle["calibrator"].predict(raw_probabilities)
    inference_seconds = time.perf_counter() - inference_started
    threshold = float(bundle["threshold"])
    target_split = DataSplit(
        name=f"{experiment}_target_test_seed{seed}",
        role="target_test",
        X=transformed,
        y=np.asarray(target_y, dtype=np.int64),
        raw=target_X,
    )
    reset_audit()
    audit("final_evaluation", target_split)
    target_metrics, target_classes = _metric_row(
        target_y,
        probabilities,
        threshold,
    )
    target_metrics.update(
        {
            "experiment": experiment,
            "source": EXPERIMENTS[experiment]["source_dataset"],
            "target": EXPERIMENTS[experiment]["target_dataset"],
            "seed": int(seed),
            "class_weight_candidate": selected_candidate,
            "source_validation_selected": True,
            "target_evaluation_is_exploratory": True,
            "training_time_seconds": float(
                config["validation_metrics"]["model_training_seconds"]
            ),
            "inference_time_seconds": float(inference_seconds),
            "inference_ms_per_sample": (
                1000 * inference_seconds / max(len(target_y), 1)
            ),
            "model_size_bytes": Path(config["model_artifact"]).stat().st_size,
        }
    )

    target_ids = target_X.attrs["source_sample_ids"]
    categories = (
        target_categories.astype(str).to_numpy()
        if target_categories is not None
        else np.repeat("", len(target_y))
    )
    predictions = pd.DataFrame(
        {
            "sample_id": target_ids,
            "archive_member": target_X.attrs["source_member_names"],
            "source_row_number": target_X.attrs["source_row_numbers"],
            "actual_label": np.asarray(target_y, dtype=np.int64),
            "predicted_label": (probabilities >= threshold).astype(np.int64),
            "attack_probability": probabilities,
            "attack_category": categories,
            "threshold": threshold,
        }
    )
    prediction_path = output_dir / "predictions" / f"{prefix}_target_test.csv"
    _write_csv(predictions, prediction_path)
    target_metrics["prediction_path"] = str(prediction_path.resolve())

    class_frame = pd.DataFrame(target_classes.tolist())
    class_frame.insert(0, "class_weight_candidate", selected_candidate)
    class_frame.insert(0, "experiment", experiment)
    class_frame.insert(0, "cohort", "target_test_exploratory")
    _write_csv(
        class_frame,
        output_dir / "metrics" / f"{prefix}_target_per_class.csv",
    )
    from sklearn.metrics import confusion_matrix

    matrix = confusion_matrix(
        target_y,
        predictions["predicted_label"],
        labels=[0, 1],
    )
    _write_csv(
        pd.DataFrame(
            [
                {
                    "actual_class": actual,
                    "predicted_class": predicted,
                    "count": int(matrix[actual, predicted]),
                }
                for actual in (0, 1)
                for predicted in (0, 1)
            ]
        ),
        output_dir / "confusion_matrices" / f"{prefix}_target_test.csv",
    )
    audit_path = output_dir / "leakage_audits" / f"{prefix}_target_audit.json"
    if not leakage_report(audit_path):
        raise RuntimeError(f"Target evaluation audit failed for {prefix}.")
    target_metrics["leakage_audit_path"] = str(audit_path.resolve())
    config.update(
        {
            "status": "evaluated_target_exploratory",
            "target_labels_used_for_selection": False,
            "target_evaluation_is_exploratory": True,
            "target_metrics": target_metrics,
            "target_prediction_path": str(prediction_path.resolve()),
            "target_leakage_audit": str(audit_path.resolve()),
        }
    )
    _write_json(config, config_path)
    return target_metrics


def _phase2_comparisons(rows: list[dict], output_dir: Path) -> pd.DataFrame:
    baseline = pd.read_csv(ROOT / "results" / "phase2" / "baseline_results.csv")
    comparisons = []
    for row in rows:
        experiment = row["experiment"]
        reference = baseline.loc[
            (baseline["experiment"].astype(str) == experiment)
            & (
                baseline["run_id"].astype(str)
                == BASELINE_REFERENCE_IDS[experiment]
            )
            & (baseline["status"].astype(str) == "completed")
        ]
        if len(reference) != 1:
            raise RuntimeError(
                f"Frozen Phase 2 baseline not uniquely found for {experiment}."
            )
        base = reference.iloc[0]
        comparisons.append(
            {
                "experiment": experiment,
                "seed": row["seed"],
                "class_weight_candidate": row["class_weight_candidate"],
                "phase2_reference_run_id": BASELINE_REFERENCE_IDS[experiment],
                "baseline_macro_f1": float(base["macro_f1"]),
                "target_macro_f1": float(row["macro_f1"]),
                "delta_macro_f1": float(row["macro_f1"]) - float(base["macro_f1"]),
                "baseline_attack_recall": float(base["attack_recall"]),
                "target_attack_recall": float(row["attack_recall"]),
                "delta_attack_recall": (
                    float(row["attack_recall"]) - float(base["attack_recall"])
                ),
                "baseline_fpr": float(base["fpr"]),
                "target_fpr": float(row["fpr"]),
                "delta_fpr": float(row["fpr"]) - float(base["fpr"]),
                "target_results_used_for_selection": False,
                "evaluation_status": "exploratory_target_diagnostic",
            }
        )
    result = pd.DataFrame(comparisons)
    _write_csv(result, output_dir / "metrics" / "selected_target_phase2_comparison.csv")
    return result


def _write_report(
    config: dict,
    source_rows: list[dict],
    target_rows: list[dict],
    phase2_comparisons: pd.DataFrame,
    output_dir: Path,
) -> Path:
    lines = [
        "# Phase 3 Random Forest Stability Report",
        "",
        "## Scope and safeguards",
        "",
        "This run compares unweighted, balanced, and balanced-subsample Random Forests "
        "for CIC-IDS2017 and UNSW-NB15 in both transfer directions. All Phase 2 and initial "
        "Phase 3 outputs remain unchanged. Candidate and threshold selection use source data "
        "only. Target archives and labels are loaded only after both directions' source-only "
        "candidate selections are complete.",
        "",
        "The target results are exploratory diagnostics: E1/E2 target data and metrics have "
        "already been examined in earlier runs, so these results are not a fresh blind test. "
        "CIC integrity is recorded as CRC-passed. UNSW integrity is recorded as a successful "
        "stream listing and matching manifest metadata, not a full CRC pass. Archives were "
        "not extracted or modified. ToN-IoT was not used because its manifest records "
        "truncated input.",
        "",
        "The current model feature set is six legacy columns derived from three verified "
        "common inputs: flow duration, forward packets, and backward packets. The attached "
        "class-weight CSV is from a separate extended-feature experiment and is not an "
        "apples-to-apples result for this run.",
        "",
        "Source partitions use 80% model training, 10% probability calibration, and 10% "
        "threshold validation. Exact duplicate-feature groups are kept in one partition. "
        "Thresholds maximize source-validation Macro-F1 subject to source-validation FPR "
        "at or below 5%; if no threshold satisfies the cap, the best attainable FPR/Macro-F1 "
        "trade-off is recorded and that candidate is ineligible for stable selection.",
        "",
        "## Source-only candidate results",
        "",
        "| Direction | Seed | Weight | Threshold | Val Macro-F1 | Attack recall | FPR | FNR | FPR cap met |",
        "|---|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in sorted(
        source_rows,
        key=lambda item: (
            item["experiment"],
            int(item["seed"]),
            CLASS_WEIGHT_CANDIDATES.index(item["class_weight_candidate"]),
        ),
    ):
        lines.append(
            f"| {row['experiment']} | {row['seed']} | "
            f"{row['class_weight_candidate']} | {row['threshold']:.2f} | "
            f"{row['macro_f1']:.4f} | {row['attack_recall']:.4f} | "
            f"{row['fpr']:.4f} | {row['fnr']:.4f} | "
            f"{'yes' if row['validation_fpr_cap_met'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "### Across-seed summary",
            "",
            "| Direction | Candidate | Mean Macro-F1 ± SD | Mean attack recall ± SD | Mean FPR ± SD | FPR cap met in every seed | Selected from source only |",
            "|---|---|---:|---:|---:|---|---|",
        ]
    )
    for experiment in config["experiments"]:
        for item in experiment["aggregates"]:
            lines.append(
                f"| {experiment['experiment']} | {item['class_weight_candidate']} | "
                f"{item['mean_macro_f1']:.4f} ± {item['std_macro_f1']:.4f} | "
                f"{item['mean_attack_recall']:.4f} ± {item['std_attack_recall']:.4f} | "
                f"{item['mean_fpr']:.4f} ± {item['std_fpr']:.4f} | "
                f"{'yes' if item['all_seed_fprs_within_cap'] else 'no'} | "
                f"{'yes' if item['selected'] else 'no'} |"
            )
        if experiment["selected_candidate"] is None:
            lines.append(
                f"\nNo candidate for {experiment['experiment']} met the FPR cap in every "
                "seed; no candidate was advanced to target evaluation."
            )
        else:
            lines.append(
                f"\nSource-only selected candidate for {experiment['experiment']}: "
                f"`{experiment['selected_candidate']}`."
            )
    lines.extend(
        [
            "",
            "## Selected target results (exploratory)",
            "",
            "| Direction | Seed | Selected weight | Accuracy | Macro-F1 | Weighted-F1 | Attack recall | FPR | FNR | ROC-AUC | PR-AUC |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in target_rows:
        lines.append(
            f"| {row['experiment']} | {row['seed']} | {row['class_weight_candidate']} | "
            f"{row['accuracy']:.4f} | {row['macro_f1']:.4f} | "
            f"{row['weighted_f1']:.4f} | {row['attack_recall']:.4f} | "
            f"{row['fpr']:.4f} | {row['fnr']:.4f} | "
            f"{row['roc_auc']:.4f} | {row['pr_auc']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Comparison with frozen Phase 2 baselines",
            "",
            "| Direction | Seed | Phase 2 Macro-F1 | Exploratory target Macro-F1 | Delta Macro-F1 | Phase 2 attack recall | Target attack recall | Phase 2 FPR | Target FPR |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in phase2_comparisons.iterrows():
        lines.append(
            f"| {row['experiment']} | {int(row['seed'])} | "
            f"{row['baseline_macro_f1']:.4f} | {row['target_macro_f1']:.4f} | "
            f"{row['delta_macro_f1']:+.4f} | "
            f"{row['baseline_attack_recall']:.4f} | "
            f"{row['target_attack_recall']:.4f} | "
            f"{row['baseline_fpr']:.4f} | {row['target_fpr']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Target metrics are not used to rank, select, or tune these models. See "
            "`metrics/selected_target_phase2_comparison.csv` for explicitly exploratory "
            "differences from the frozen Phase 2 reference runs. Do not interpret these "
            "previously inspected target results as an independent confirmation.",
            "",
            "## Grouping and limitations",
            "",
            "Duplicate-feature groups were isolated across train, calibration, and threshold "
            "validation. `dataset_inventory/group_split_diagnostics.csv` checks whether a "
            "capture/archive-member holdout was feasible. A one-member UNSW source file cannot "
            "support archive-member holdout. This run does not include Extra Trees, boosting, "
            "hyperparameter search, resampling, or feature ablations; those should be considered "
            "only after these source-only stability results are reviewed.",
            "",
            "## Reproducibility",
            "",
            f"- Seeds: {', '.join(map(str, config['seeds']))}.",
            f"- Command: `{config['command']}`.",
            f"- Outputs: `{output_dir}`.",
            "- Every candidate has a saved model bundle (preprocessor, classifier, calibrator, "
            "and threshold), configuration, source predictions, threshold sweep, and leakage "
            "audit. Selected candidates also have target predictions and target-evaluation "
            "audits.",
            "",
        ]
    )
    report_text = "\n".join(lines)
    report_path = output_dir / "reports" / "phase3_stability_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")
    docs_path = ROOT / "docs" / "phase3_stability_report.md"
    if docs_path.exists():
        docs_path = ROOT / "docs" / f"phase3_stability_report_{output_dir.name}.md"
    if docs_path.exists():
        raise FileExistsError(f"Refusing to overwrite an existing report: {docs_path}")
    docs_path.write_text(report_text, encoding="utf-8")
    return docs_path


def run(
    experiments: list[str],
    seeds: list[int],
    output_dir: Path,
) -> dict:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite non-empty Phase 3 stability directory: {output_dir}"
        )
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("Provide one or more unique random seeds.")
    unsupported = set(experiments) - set(EXPERIMENTS)
    if unsupported:
        raise ValueError(f"Unsupported Phase 3 directions: {sorted(unsupported)}")
    output_dir.mkdir(parents=True, exist_ok=True)
    for directory in (
        "dataset_inventory",
        "feature_engineering",
        "split_manifests",
        "trained_models",
        "training_configs",
        "training_logs",
        "predictions",
        "confusion_matrices",
        "metrics",
        "leakage_audits",
        "reports",
    ):
        (output_dir / directory).mkdir(parents=True, exist_ok=True)

    dataset_config = load_yaml(ROOT / "configs" / "dataset_config.yaml")
    experiment_config = load_yaml(ROOT / "configs" / "experiment_config.yaml")
    model_config = load_yaml(ROOT / "configs" / "model_config.yaml")
    mapping = load_mapping(str(ROOT / "configs" / "feature_mapping.yaml"))
    archive_manifest = load_json(ROOT / "results" / "reports" / "dataset_manifest.json")
    archive_records = _archive_preflight(
        dataset_config, archive_manifest, output_dir
    )
    fpr_cap = float(experiment_config.get("source_fpr_cap", 0.05))
    threshold_objective = str(
        experiment_config.get("threshold_objective", "macro_f1")
    )
    calibration_method = str(
        experiment_config.get("calibration", {}).get("method", "isotonic")
    )
    common_features = resolve_common_features(mapping, ["cic", "unsw"])
    feature_rows = []
    for feature in common_features:
        spec = mapping["common_features"][feature]
        feature_rows.append(
            {
                "feature": feature,
                "cic_column": spec["columns"]["cic"],
                "unsw_column": spec["columns"]["unsw"],
                "unit": spec.get("unit"),
                "cic_status": spec["status"]["cic"],
                "unsw_status": spec["status"]["unsw"],
                "cic_scale": spec.get("scale", {}).get("cic", 1.0),
                "unsw_scale": spec.get("scale", {}).get("unsw", 1.0),
                "compatibility": "verified or transformable for CIC/UNSW pair",
                "notes": spec.get("notes", ""),
            }
        )
    _write_csv(
        pd.DataFrame(feature_rows),
        output_dir / "feature_engineering" / "feature_mapping_report.csv",
    )

    source_cache = {}
    source_inventory_written = set()
    grouping_rows = []
    source_rows = []
    experiment_results = []
    started_utc = datetime.now(timezone.utc).isoformat()

    # Fit and select every direction using source data before loading any target role.
    for experiment in experiments:
        spec = EXPERIMENTS[experiment]
        source_key = spec["source_role"]
        dataset_key = spec["source_dataset"]
        cache_key = (source_key, FIXED_SAMPLE_SEED)
        if cache_key not in source_cache:
            _log(f"Loading source-only rows for {experiment}: {dataset_key}.")
            source_cache[cache_key] = _load_role(
                source_key,
                dataset_key,
                dataset_config,
                experiment_config,
                mapping,
            )
        X, y, _ = source_cache[cache_key]
        if dataset_key not in source_inventory_written:
            _save_dataset_inventory(
                dataset_key,
                "source",
                X,
                y,
                X.attrs.get("source_member_counts", {}),
                dataset_config["datasets"][dataset_key],
                archive_records[dataset_key],
                output_dir,
            )
            source_inventory_written.add(dataset_key)
            grouping_rows.append(
                _grouping_diagnostic(experiment, X, y, dataset_key)
            )
        split_diagnostic_path = (
            output_dir / "dataset_inventory" / "group_split_diagnostics.csv"
        )
        _write_csv(pd.DataFrame(grouping_rows), split_diagnostic_path)

        model_features = harmonised_feature_columns(common_features, "legacy")
        if X.columns.tolist() != model_features:
            raise RuntimeError(
                f"{experiment} feature order differs from frozen Phase 2 order."
            )
        base_parameters = (
            baseline_rf_parameters(required=True)
            if experiment == "E1"
            else dict(model_config["baselines"]["random_forest"])
        )
        log_path = output_dir / "training_logs" / f"{experiment}.log"
        _log(
            f"Starting {experiment} source-only candidate fits for seeds {seeds}.",
            log_path,
        )
        experiment_seed_rows = []
        source_split_summaries = []
        for seed in seeds:
            splits = _three_way_group_split(
                X,
                y,
                X.attrs["source_groups"],
                seed,
            )
            manifest_frame = _source_split_manifest(
                experiment,
                seed,
                X,
                y,
                splits,
            )
            _write_csv(
                manifest_frame,
                output_dir
                / "split_manifests"
                / f"{experiment}_seed{seed}_source_splits.csv",
            )
            source_split_summaries.append(
                {
                    "experiment": experiment,
                    "seed": int(seed),
                    **{
                        f"{name}_rows": int(len(indices))
                        for name, indices in splits.items()
                    },
                    **{
                        f"{name}_attack_rate": float(np.mean(y[indices]))
                        for name, indices in splits.items()
                    },
                }
            )
            for candidate in CLASS_WEIGHT_CANDIDATES:
                _log(
                    f"Fitting {experiment}/{candidate} with seed {seed}.",
                    log_path,
                )
                parameters = _candidate_parameters(
                    base_parameters,
                    candidate,
                    seed,
                )
                result = _fit_candidate(
                    experiment,
                    seed,
                    candidate,
                    X,
                    y,
                    splits,
                    parameters,
                    calibration_method,
                    fpr_cap,
                    threshold_objective,
                    output_dir,
                )
                experiment_seed_rows.append(result)
                source_rows.append(result)
                _log(
                    f"Finished {experiment}/{candidate}/seed{seed}: "
                    f"Macro-F1={result['macro_f1']:.4f}, "
                    f"attack recall={result['attack_recall']:.4f}, "
                    f"FPR={result['fpr']:.4f}.",
                    log_path,
                )
        _write_csv(
            pd.DataFrame(source_split_summaries),
            output_dir / "metrics" / f"{experiment}_split_statistics.csv",
        )
        selection = _aggregate_source_results(
            experiment,
            source_rows,
            seeds,
            fpr_cap,
            output_dir,
        )
        experiment_results.append(selection)
        _write_json(
            selection,
            output_dir / "metrics" / f"{experiment}_source_selection.json",
        )
        _log(
            f"{experiment} source-only candidate selection: "
            f"{selection['selected_candidate'] or 'none met the cap in every seed'}.",
            log_path,
        )

    selected_by_experiment = {
        item["experiment"]: item["selected_candidate"]
        for item in experiment_results
    }
    target_rows = []
    target_inventory_written = set()
    for experiment in experiments:
        candidate = selected_by_experiment[experiment]
        if candidate is None:
            continue
        spec = EXPERIMENTS[experiment]
        target_key = spec["target_role"]
        dataset_key = spec["target_dataset"]
        target_cache_key = (target_key, FIXED_SAMPLE_SEED)
        if target_cache_key not in source_cache:
            _log(
                f"Source selection is complete; loading held-out target rows for {experiment}.",
                output_dir / "training_logs" / f"{experiment}.log",
            )
            source_cache[target_cache_key] = _load_role(
                target_key,
                dataset_key,
                dataset_config,
                experiment_config,
                mapping,
            )
        target_data = source_cache[target_cache_key]
        target_X, target_y, _ = target_data
        if dataset_key not in target_inventory_written:
            _save_dataset_inventory(
                dataset_key,
                "target_exploratory",
                target_X,
                target_y,
                target_X.attrs.get("source_member_counts", {}),
                dataset_config["datasets"][dataset_key],
                archive_records[dataset_key],
                output_dir,
            )
            target_inventory_written.add(dataset_key)
        _write_csv(
            _source_split_manifest(
                experiment,
                FIXED_SAMPLE_SEED,
                target_X,
                target_y,
                {"target_test": np.arange(len(target_X), dtype=np.int64)},
            ).drop(columns=["label"]),
            output_dir
            / "split_manifests"
            / f"{experiment}_target_samples_seed{FIXED_SAMPLE_SEED}.csv",
        )
        for seed in seeds:
            result = _evaluate_selected_target(
                experiment,
                candidate,
                seed,
                target_data,
                output_dir,
            )
            target_rows.append(result)
            _log(
                f"Exploratory target result {experiment}/{candidate}/seed{seed}: "
                f"Macro-F1={result['macro_f1']:.4f}, "
                f"attack recall={result['attack_recall']:.4f}, "
                f"FPR={result['fpr']:.4f}.",
                output_dir / "training_logs" / f"{experiment}.log",
            )

    _write_csv(
        pd.DataFrame(source_rows),
        output_dir / "metrics" / "source_candidate_metrics.csv",
    )
    _write_csv(
        pd.DataFrame(target_rows),
        output_dir / "metrics" / "selected_target_metrics_exploratory.csv",
    )
    comparisons = _phase2_comparisons(target_rows, output_dir) if target_rows else pd.DataFrame()
    config = {
        "status": "completed",
        "phase": "Phase 3 multi-seed Random Forest stability",
        "started_utc": started_utc,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "command": subprocess.list2cmdline(
            [
                sys.executable,
                *(["-B"] if sys.dont_write_bytecode else []),
                *sys.argv,
            ]
        ),
        "experiments": experiment_results,
        "seeds": [int(seed) for seed in seeds],
        "candidate_class_weights": {
            "unweighted": None,
            "balanced": "balanced",
            "balanced_subsample": "balanced_subsample",
        },
        "sampling": {
            "source_sample_seed_fixed": FIXED_SAMPLE_SEED,
            "target_sample_seed_fixed": FIXED_SAMPLE_SEED,
            "max_rows_per_dataset": int(
                experiment_config.get("max_rows_per_dataset", 200_000)
            ),
        },
        "source_partition": {
            "source_train_fraction": SOURCE_TRAIN_FRACTION,
            "calibration_fraction": (
                (1.0 - SOURCE_TRAIN_FRACTION)
                * CALIBRATION_FRACTION_OF_HOLDOUT
            ),
            "threshold_validation_fraction": (
                (1.0 - SOURCE_TRAIN_FRACTION)
                * (1.0 - CALIBRATION_FRACTION_OF_HOLDOUT)
            ),
            "grouping": "identical harmonized feature rows remain in one partition",
        },
        "selection": {
            "fpr_cap": fpr_cap,
            "objective": threshold_objective,
            "selection_scope": "source threshold-validation across all requested seeds",
            "target_metrics_used_for_selection": False,
            "stable_fpr_rule": "candidate must meet the cap in every requested seed",
        },
        "target_evaluation": {
            "status": "exploratory_only",
            "previously_examined": True,
            "target_evaluated_only_after_all_source_selections": True,
            "not_a_fresh_blind_test": True,
        },
        "dataset_scope": ["CIC-IDS2017", "UNSW-NB15"],
        "ToN-IoT": {
            "status": "not_used",
            "reason": "Existing manifest records truncated input.",
        },
        "archives_extracted_or_modified": False,
        "archive_records": archive_records,
        "phase2_comparison_path": (
            str((output_dir / "metrics" / "selected_target_phase2_comparison.csv").resolve())
            if len(comparisons)
            else None
        ),
        "git_commit": git_commit_hash(),
        "package_versions": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "pandas", "scikit-learn", "joblib")
        },
    }
    docs_path = _write_report(
        config, source_rows, target_rows, comparisons, output_dir
    )
    config["report_path"] = str(docs_path.resolve())
    _write_json(config, output_dir / "run_config.json")
    return config


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run multi-seed Phase 3 source-only Random Forest stability experiments."
        )
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=sorted(EXPERIMENTS),
        default=["E1", "E2"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 42])
    parser.add_argument(
        "--output-dir",
        default="",
        help="Unique output directory; defaults to a timestamped Phase 3 directory.",
    )
    args = parser.parse_args()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else ROOT / "results" / "phase3" / "stability" / timestamp
    )
    result = run(args.experiments, args.seeds, output_dir)
    print(
        f"Completed Phase 3 source stability run for {', '.join(args.experiments)} "
        f"using seeds {args.seeds}. Outputs: {output_dir}"
    )
    for experiment in result["experiments"]:
        print(
            f"{experiment['experiment']} selected from source only: "
            f"{experiment['selected_candidate'] or 'none met the FPR cap in every seed'}"
        )


if __name__ == "__main__":
    main()

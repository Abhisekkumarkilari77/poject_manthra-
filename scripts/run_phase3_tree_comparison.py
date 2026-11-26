"""Compare Extra Trees and HistGradientBoosting with frozen Phase 3 Random Forests."""

import argparse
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
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_phase3_initial_models import (  # noqa: E402
    _metric_row,
    _write_csv,
    _write_json,
)
from scripts.run_phase3_stability import (  # noqa: E402
    EXPERIMENTS,
    _load_role,
)
from src.data.feature_mapping import load_mapping  # noqa: E402
from src.data.preprocessing import make_preprocessor  # noqa: E402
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

DEFAULT_SEEDS = (11, 22, 42)
WEIGHT_CANDIDATES = ("unweighted", "balanced")
FPR_CAP = 0.05
SOURCE_ROLES = (
    "source_train",
    "source_calibration",
    "source_threshold_validation",
)


def _log(message: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = f"{datetime.now(timezone.utc).isoformat()} {message}"
    print(line, flush=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(line + "\n")


def _read_split_indices(
    manifest_path: Path, X: pd.DataFrame, y: np.ndarray, seed: int
) -> dict[str, np.ndarray]:
    manifest = pd.read_csv(manifest_path, dtype={"sample_id": str})
    sample_ids = np.asarray(X.attrs["source_sample_ids"], dtype=str)
    if len(manifest) != len(X) or not np.array_equal(
        manifest["sample_id"].to_numpy(dtype=str), sample_ids
    ):
        raise RuntimeError(
            f"Loaded source rows differ from the frozen sample manifest: {manifest_path}"
        )
    saved_groups = np.asarray(
        [int(value) for value in manifest["duplicate_group_hash"]],
        dtype=np.uint64,
    )
    if not np.array_equal(
        saved_groups, np.asarray(X.attrs["source_groups"], dtype=np.uint64)
    ):
        raise RuntimeError(f"Loaded source features differ from {manifest_path}.")
    if not np.array_equal(
        manifest["label"].to_numpy(dtype=np.int64),
        np.asarray(y, dtype=np.int64),
    ):
        raise RuntimeError(f"Loaded source labels differ from {manifest_path}.")
    if set(manifest["seed"].astype(int)) != {int(seed)}:
        raise RuntimeError(f"Unexpected seed in source split manifest: {manifest_path}")
    roles = manifest["role"].astype(str).to_numpy()
    if set(roles) != set(SOURCE_ROLES):
        raise RuntimeError(f"Unexpected split roles in {manifest_path}.")
    splits = {
        role: np.flatnonzero(roles == role).astype(np.int64)
        for role in SOURCE_ROLES
    }
    if sum(map(len, splits.values())) != len(X):
        raise RuntimeError(f"Frozen source split is incomplete: {manifest_path}")
    groups = np.asarray(X.attrs["source_groups"])
    group_sets = {
        role: set(groups[indices].tolist()) for role, indices in splits.items()
    }
    for index, role in enumerate(SOURCE_ROLES):
        for other_role in SOURCE_ROLES[index + 1 :]:
            if group_sets[role] & group_sets[other_role]:
                raise RuntimeError(
                    f"Duplicate-feature group leakage in {manifest_path}."
                )
    return splits


def _candidate_id(family: str, weight: str) -> str:
    return f"{family}_{weight}"


def _model_parameters(
    family: str, weight: str, seed: int, rf_parameters: dict
) -> dict:
    class_weight = None if weight == "unweighted" else "balanced"
    if family == "ExtraTrees":
        return {
            "n_estimators": int(rf_parameters.get("n_estimators", 200)),
            "max_depth": rf_parameters.get("max_depth"),
            "min_samples_leaf": int(rf_parameters.get("min_samples_leaf", 2)),
            "max_features": rf_parameters.get("max_features", "sqrt"),
            "class_weight": class_weight,
            "n_jobs": 1,
            "random_state": int(seed),
        }
    if family == "HistGradientBoosting":
        return {
            "learning_rate": 0.1,
            "max_iter": 200,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 20,
            "l2_regularization": 1.0,
            "early_stopping": False,
            "class_weight": class_weight,
            "random_state": int(seed),
        }
    raise ValueError(f"Unsupported candidate model family: {family}")


def _new_classifier(family: str, parameters: dict):
    if family == "ExtraTrees":
        return ExtraTreesClassifier(**parameters)
    if family == "HistGradientBoosting":
        return HistGradientBoostingClassifier(**parameters)
    raise ValueError(f"Unsupported candidate model family: {family}")


def _threshold_sweep(
    y_true: np.ndarray, probabilities: np.ndarray, fpr_cap: float
) -> tuple[float, dict, pd.DataFrame, bool, float | None, float | None]:
    rows = []
    for threshold in np.round(np.arange(0.05, 0.951, 0.01), 2):
        metrics, _ = _metric_row(y_true, probabilities, float(threshold))
        metrics["threshold"] = float(threshold)
        metrics["within_fpr_cap"] = bool(metrics["fpr"] <= fpr_cap)
        rows.append(metrics)
    table = pd.DataFrame(rows)
    eligible = table.loc[table["within_fpr_cap"]].copy()
    if len(eligible):
        eligible["threshold_distance"] = (eligible["threshold"] - 0.5).abs()
        selected = eligible.sort_values(
            ["macro_f1", "threshold_distance", "threshold"],
            ascending=[False, True, True],
            kind="stable",
        ).iloc[0]
        best_accuracy = eligible.sort_values(
            ["accuracy", "threshold_distance", "threshold"],
            ascending=[False, True, True],
            kind="stable",
        ).iloc[0]
        cap_met = True
        accuracy_threshold = float(best_accuracy["threshold"])
        accuracy_score = float(best_accuracy["accuracy"])
    else:
        table["threshold_distance"] = (table["threshold"] - 0.5).abs()
        selected = table.sort_values(
            ["fpr", "macro_f1", "threshold_distance", "threshold"],
            ascending=[True, False, True, True],
            kind="stable",
        ).iloc[0]
        cap_met = False
        accuracy_threshold = None
        accuracy_score = None
    return (
        float(selected["threshold"]),
        selected.to_dict(),
        table,
        cap_met,
        accuracy_threshold,
        accuracy_score,
    )


def _annotate_frozen_rf_accuracy(
    frozen_rf: pd.DataFrame, frozen_run_dir: Path
) -> pd.DataFrame:
    annotated = frozen_rf.copy()
    best_accuracies = []
    for row in annotated.itertuples():
        sweep_path = (
            frozen_run_dir
            / "metrics"
            / f"{row.experiment}_{row.class_weight_candidate}_seed{int(row.seed)}_thresholds.csv"
        )
        if not sweep_path.is_file():
            raise FileNotFoundError(f"Frozen RF threshold sweep is missing: {sweep_path}")
        sweep = pd.read_csv(sweep_path)
        eligible = sweep.loc[sweep["fpr"] <= FPR_CAP].copy()
        if eligible.empty:
            best_accuracies.append(np.nan)
            continue
        eligible["threshold_distance"] = (eligible["threshold"] - 0.5).abs()
        best = eligible.sort_values(
            ["accuracy", "threshold_distance", "threshold"],
            ascending=[False, True, True],
            kind="stable",
        ).iloc[0]
        best_accuracies.append(float(best["accuracy"]))
    annotated["accuracy_at_best_accuracy_threshold"] = best_accuracies
    return annotated


def _fit_candidate(
    experiment: str,
    family: str,
    weight: str,
    seed: int,
    X: pd.DataFrame,
    y: np.ndarray,
    splits: dict[str, np.ndarray],
    parameters: dict,
    calibration_method: str,
    output_dir: Path,
) -> dict:
    candidate = _candidate_id(family, weight)
    roles = {
        "source_train": "source_train",
        "source_calibration": "source_calibration",
        "source_threshold_validation": "source_val",
    }
    split_data = {}
    for name, indices in splits.items():
        raw = X.iloc[indices].reset_index(drop=True)
        split_data[name] = DataSplit(
            name=f"{experiment}_{candidate}_{name}_seed{seed}",
            role=roles[name],
            X=None,
            y=np.asarray(y)[indices],
            raw=raw,
        )

    reset_audit()
    preprocessor = FrozenPipeline(
        make_preprocessor(list(X.columns), [])
    ).fit(split_data["source_train"]).freeze()
    transformed = {
        name: preprocessor.transform(split.raw)
        for name, split in split_data.items()
    }
    model_splits = {
        name: DataSplit(
            name=split.name,
            role=split.role,
            X=transformed[name],
            y=split.y,
            raw=split.raw,
        )
        for name, split in split_data.items()
    }

    classifier = _new_classifier(family, parameters)
    require_source(model_splits["source_train"], f"{family.lower()}_fit")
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
    validation_split = model_splits["source_threshold_validation"]
    raw_probabilities = classifier.predict_proba(validation_split.X)[:, 1]
    probabilities = calibrator.predict(raw_probabilities)
    require_source(validation_split, "threshold_selection")
    (
        threshold,
        selected_metrics,
        threshold_table,
        cap_met,
        accuracy_threshold,
        accuracy_at_threshold,
    ) = _threshold_sweep(validation_split.y, probabilities, FPR_CAP)
    validation_metrics, per_class = _metric_row(
        validation_split.y,
        probabilities,
        threshold,
    )
    validation_metrics.update(
        {
            "experiment": experiment,
            "model_family": family,
            "candidate": candidate,
            "class_weight_candidate": weight,
            "seed": int(seed),
            "threshold": threshold,
            "validation_fpr_cap": FPR_CAP,
            "validation_fpr_cap_met": bool(cap_met),
            "accuracy_best_threshold_under_fpr_cap": accuracy_threshold,
            "accuracy_at_best_accuracy_threshold": accuracy_at_threshold,
            "model_training_seconds": float(model_training_seconds),
            "source_train_rows": int(len(splits["source_train"])),
            "source_calibration_rows": int(len(splits["source_calibration"])),
            "source_threshold_validation_rows": int(
                len(splits["source_threshold_validation"])
            ),
            "calibration_method": calibration_method,
        }
    )
    if not np.isclose(
        float(selected_metrics["macro_f1"]), validation_metrics["macro_f1"]
    ):
        raise RuntimeError("Threshold selection metrics do not match final metrics.")

    prefix = f"{experiment}_{candidate}_seed{seed}"
    dirs = {
        name: output_dir / name
        for name in (
            "metrics",
            "predictions",
            "trained_models",
            "training_configs",
            "leakage_audits",
        )
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)

    per_class_frame = pd.DataFrame(per_class.tolist())
    per_class_frame.insert(0, "seed", int(seed))
    per_class_frame.insert(0, "model_family", family)
    per_class_frame.insert(0, "experiment", experiment)
    _write_csv(
        per_class_frame,
        dirs["metrics"] / f"{prefix}_source_per_class.csv",
    )
    threshold_table.insert(0, "seed", int(seed))
    threshold_table.insert(0, "candidate", candidate)
    threshold_table.insert(0, "experiment", experiment)
    _write_csv(threshold_table, dirs["metrics"] / f"{prefix}_thresholds.csv")

    source_ids = np.asarray(X.attrs["source_sample_ids"], dtype=str)
    source_predictions = pd.DataFrame(
        {
            "sample_id": source_ids[splits["source_threshold_validation"]],
            "actual_label": validation_split.y,
            "raw_attack_probability": raw_probabilities,
            "calibrated_attack_probability": probabilities,
            "predicted_label": (probabilities >= threshold).astype(np.int64),
            "threshold": threshold,
        }
    )
    _write_csv(
        source_predictions,
        dirs["predictions"] / f"{prefix}_source_threshold_validation.csv",
    )

    audit_path = dirs["leakage_audits"] / f"{prefix}_source_audit.json"
    if not leakage_report(audit_path):
        raise RuntimeError(f"Source-only leakage audit failed for {prefix}.")
    model_path = dirs["trained_models"] / f"{prefix}.joblib"
    joblib.dump(
        {
            "preprocessor": preprocessor,
            "classifier": classifier,
            "calibrator": calibrator,
            "threshold": threshold,
            "accuracy_best_threshold_under_fpr_cap": accuracy_threshold,
            "feature_columns": list(X.columns),
            "experiment": experiment,
            "model_family": family,
            "class_weight_candidate": weight,
            "seed": int(seed),
        },
        model_path,
        compress=3,
    )
    config = {
        "status": "trained_source_only",
        "experiment": experiment,
        "model_family": family,
        "candidate": candidate,
        "class_weight_candidate": weight,
        "seed": int(seed),
        "sample_seed": 11,
        "model_parameters": parameters,
        "feature_columns": list(X.columns),
        "split_rows": {
            name: int(len(indices)) for name, indices in splits.items()
        },
        "split_manifest_reused": True,
        "preprocessor_fit_role": "source_train",
        "calibrator_fit_role": "source_calibration",
        "threshold_selection_role": "source_val",
        "threshold_objective": "macro_f1",
        "threshold": threshold,
        "source_fpr_cap": FPR_CAP,
        "source_fpr_cap_met": bool(cap_met),
        "accuracy_best_threshold_under_fpr_cap": accuracy_threshold,
        "accuracy_at_best_accuracy_threshold": accuracy_at_threshold,
        "calibration_method": calibration_method,
        "validation_metrics": validation_metrics,
        "model_training_seconds": float(model_training_seconds),
        "model_artifact": str(model_path.resolve()),
        "source_leakage_audit": str(audit_path.resolve()),
        "target_data_used_for_selection": False,
        "target_labels_used_for_selection": False,
        "dataset_archives_extracted_or_modified": False,
        "git_commit": git_commit_hash(),
    }
    config_path = dirs["training_configs"] / f"{prefix}.json"
    _write_json(config, config_path)
    validation_metrics.update(
        {
            "model_path": str(model_path.resolve()),
            "model_size_bytes": model_path.stat().st_size,
            "source_audit_path": str(audit_path.resolve()),
            "config_path": str(config_path.resolve()),
        }
    )
    return validation_metrics


def _aggregate(
    rows: list[dict], frozen_rf: pd.DataFrame, seeds: list[int]
) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    aggregate_rows = []
    for candidate in sorted(frame["candidate"].unique()):
        subset = frame.loc[frame["candidate"] == candidate]
        complete = set(subset["seed"].astype(int)) == set(seeds)
        all_fprs_within_cap = bool(
            complete and (subset["fpr"] <= FPR_CAP).all()
        )
        accuracy_at_cap = pd.to_numeric(
            subset["accuracy_at_best_accuracy_threshold"], errors="coerce"
        )
        aggregate_rows.append(
            {
                "experiment": str(subset["experiment"].iloc[0]),
                "model_family": str(subset["model_family"].iloc[0]),
                "candidate": candidate,
                "seed_count": int(subset["seed"].nunique()),
                "all_seeds_present": bool(complete),
                "mean_accuracy": float(subset["accuracy"].mean()),
                "std_accuracy": (
                    float(subset["accuracy"].std(ddof=1))
                    if len(subset) > 1
                    else 0.0
                ),
                "mean_accuracy_at_best_accuracy_threshold": float(
                    accuracy_at_cap.mean()
                    if all_fprs_within_cap and accuracy_at_cap.notna().all()
                    else np.nan
                ),
                "mean_macro_f1": float(subset["macro_f1"].mean()),
                "std_macro_f1": (
                    float(subset["macro_f1"].std(ddof=1))
                    if len(subset) > 1
                    else 0.0
                ),
                "mean_attack_recall": float(subset["attack_recall"].mean()),
                "mean_fpr": float(subset["fpr"].mean()),
                "all_seed_fprs_within_cap": all_fprs_within_cap,
                "seed_fpr_values": json.dumps(
                    {
                        str(int(row.seed)): float(row.fpr)
                        for row in subset.itertuples()
                    },
                    sort_keys=True,
                ),
            }
        )
    aggregate = pd.DataFrame(aggregate_rows)

    for candidate in sorted(frozen_rf["class_weight_candidate"].unique()):
        subset = frozen_rf.loc[
            (frozen_rf["experiment"] == str(frame["experiment"].iloc[0]))
            & (frozen_rf["class_weight_candidate"] == candidate)
        ]
        complete = set(subset["seed"].astype(int)) == set(seeds)
        all_fprs_within_cap = bool(
            complete and (subset["fpr"] <= FPR_CAP).all()
        )
        accuracy_at_cap = pd.to_numeric(
            subset["accuracy_at_best_accuracy_threshold"], errors="coerce"
        )
        aggregate.loc[len(aggregate)] = {
            "experiment": str(frame["experiment"].iloc[0]),
            "model_family": "RandomForest (frozen)",
            "candidate": f"RandomForest_{candidate}",
            "seed_count": int(subset["seed"].nunique()),
            "all_seeds_present": bool(complete),
            "mean_accuracy": float(subset["accuracy"].mean()),
            "std_accuracy": (
                float(subset["accuracy"].std(ddof=1)) if len(subset) > 1 else 0.0
            ),
            "mean_accuracy_at_best_accuracy_threshold": float(
                accuracy_at_cap.mean()
                if all_fprs_within_cap and accuracy_at_cap.notna().all()
                else np.nan
            ),
            "mean_macro_f1": float(subset["macro_f1"].mean()),
            "std_macro_f1": (
                float(subset["macro_f1"].std(ddof=1))
                if len(subset) > 1
                else 0.0
            ),
            "mean_attack_recall": float(subset["attack_recall"].mean()),
            "mean_fpr": float(subset["fpr"].mean()),
            "all_seed_fprs_within_cap": all_fprs_within_cap,
            "seed_fpr_values": json.dumps(
                {
                    str(int(row.seed)): float(row.fpr)
                    for row in subset.itertuples()
                },
                sort_keys=True,
            ),
        }
    return aggregate


def _select_candidates(
    aggregate: pd.DataFrame, experiment: str
) -> dict:
    result = {
        "experiment": experiment,
        "models": {},
        "best_accuracy_candidate": None,
        "overall": None,
    }
    for family in ("ExtraTrees", "HistGradientBoosting"):
        eligible = aggregate.loc[
            (aggregate["model_family"] == family)
            & aggregate["all_seed_fprs_within_cap"].astype(bool)
        ]
        if len(eligible):
            selected = eligible.sort_values(
                [
                    "mean_macro_f1",
                    "mean_attack_recall",
                    "mean_fpr",
                    "std_macro_f1",
                ],
                ascending=[False, False, True, True],
                kind="stable",
            ).iloc[0]
            result["models"][family] = str(selected["candidate"])
        else:
            result["models"][family] = None

    accuracy_eligible = aggregate.loc[
        aggregate["model_family"].isin(("ExtraTrees", "HistGradientBoosting"))
        & aggregate["all_seed_fprs_within_cap"].astype(bool)
    ]
    if len(accuracy_eligible):
        best_accuracy = accuracy_eligible.sort_values(
            [
                "mean_accuracy_at_best_accuracy_threshold",
                "mean_macro_f1",
                "mean_fpr",
            ],
            ascending=[False, False, True],
            kind="stable",
        ).iloc[0]
        result["best_accuracy_candidate"] = {
            "candidate": str(best_accuracy["candidate"]),
            "model_family": str(best_accuracy["model_family"]),
            "mean_source_accuracy_under_fpr_cap": float(
                best_accuracy["mean_accuracy_at_best_accuracy_threshold"]
            ),
            "selection_role": "source-only supplemental accuracy leaderboard",
        }

    eligible = aggregate.loc[
        aggregate["all_seed_fprs_within_cap"].astype(bool)
    ]
    if len(eligible):
        selected = eligible.sort_values(
            [
                "mean_macro_f1",
                "mean_attack_recall",
                "mean_fpr",
                "std_macro_f1",
            ],
            ascending=[False, False, True, True],
            kind="stable",
        ).iloc[0]
        result["overall"] = {
            "candidate": str(selected["candidate"]),
            "model_family": str(selected["model_family"]),
            "mean_macro_f1": float(selected["mean_macro_f1"]),
        }
    return result


def _evaluate_target(
    experiment: str,
    candidate: str,
    seed: int,
    target_data: tuple[pd.DataFrame, np.ndarray, pd.Series | None],
    output_dir: Path,
) -> dict:
    target_X, target_y, _ = target_data
    prefix = f"{experiment}_{candidate}_seed{seed}"
    model_path = output_dir / "trained_models" / f"{prefix}.joblib"
    bundle = joblib.load(model_path)
    started = time.perf_counter()
    transformed = bundle["preprocessor"].transform(target_X)
    raw_probabilities = bundle["classifier"].predict_proba(transformed)[:, 1]
    probabilities = bundle["calibrator"].predict(raw_probabilities)
    inference_seconds = time.perf_counter() - started
    threshold = float(bundle["threshold"])
    target_split = DataSplit(
        name=f"{experiment}_{candidate}_target_test_seed{seed}",
        role="target_test",
        X=transformed,
        y=np.asarray(target_y, dtype=np.int64),
        raw=target_X,
    )
    reset_audit()
    audit("final_evaluation", target_split)
    metrics, per_class = _metric_row(target_y, probabilities, threshold)
    metrics.update(
        {
            "experiment": experiment,
            "model_family": bundle["model_family"],
            "candidate": candidate,
            "seed": int(seed),
            "target_evaluation_is_exploratory": True,
            "inference_time_seconds": float(inference_seconds),
            "inference_ms_per_sample": (
                1000 * inference_seconds / max(len(target_y), 1)
            ),
            "model_size_bytes": model_path.stat().st_size,
        }
    )
    target_dir = output_dir / "predictions"
    target_dir.mkdir(parents=True, exist_ok=True)
    target_ids = np.asarray(target_X.attrs["source_sample_ids"], dtype=str)
    predicted = (probabilities >= threshold).astype(np.int64)
    prediction_path = target_dir / f"{prefix}_target_test_exploratory.csv"
    _write_csv(
        pd.DataFrame(
            {
                "sample_id": target_ids,
                "actual_label": np.asarray(target_y, dtype=np.int64),
                "predicted_label": predicted,
                "attack_probability": probabilities,
                "threshold": threshold,
            }
        ),
        prediction_path,
    )
    metrics["prediction_path"] = str(prediction_path.resolve())

    per_class_frame = pd.DataFrame(per_class.tolist())
    per_class_frame.insert(0, "seed", int(seed))
    per_class_frame.insert(0, "candidate", candidate)
    per_class_frame.insert(0, "experiment", experiment)
    per_class_frame.to_csv(
        output_dir / "metrics" / f"{prefix}_target_per_class.csv", index=False
    )
    matrix = confusion_matrix(target_y, predicted, labels=[0, 1])
    _write_csv(
        pd.DataFrame(
            [
                {
                    "actual_class": actual,
                    "predicted_class": predicted_class,
                    "count": int(matrix[actual, predicted_class]),
                }
                for actual in (0, 1)
                for predicted_class in (0, 1)
            ]
        ),
        output_dir / "confusion_matrices" / f"{prefix}_target_test.csv",
    )
    audit_path = output_dir / "leakage_audits" / f"{prefix}_target_audit.json"
    if not leakage_report(audit_path):
        raise RuntimeError(f"Target evaluation audit failed for {prefix}.")
    metrics["target_audit_path"] = str(audit_path.resolve())
    return metrics


def _write_report(
    output_dir: Path,
    seeds: list[int],
    selections: list[dict],
    aggregate_frames: list[pd.DataFrame],
    target_rows: list[dict],
    frozen_target: pd.DataFrame,
    command: str,
    calibration_method: str,
) -> Path:
    aggregates = pd.concat(aggregate_frames, ignore_index=True)
    lines = [
        "# Phase 3 Extra Trees and HistGradientBoosting Comparison",
        "",
        "## Protocol",
        "",
        "This is a controlled comparison with the frozen multi-seed Random Forest "
        "source-validation results. It reuses the saved source sample order and exact "
        "train/calibration/threshold-validation split manifests for seeds 11, 22, and 42. "
        "The preprocessor is fit on source training data only, probability calibration is "
        "fit on the separate source calibration partition, and thresholds are selected on "
        "source threshold-validation data only.",
        "",
        "The primary threshold objective remains source Macro-F1 subject to FPR <= 5%. "
        "Stable candidates must meet that cap for every seed. Accuracy is recorded at the "
        "primary threshold, and an additional source-only accuracy-maximizing threshold "
        "under the same FPR cap is reported as a diagnostic; it does not replace the "
        "predeclared Macro-F1 selection rule.",
        "",
        "Target scores are exploratory diagnostics only because E1/E2 target data were "
        "examined in earlier runs. They were loaded only after all source selections and "
        "were not used to select models or thresholds. No accuracy improvement is claimed "
        "unless it is measured, repeatable on source validation, and meets the FPR rule.",
        "",
        "The attached `class_weight_comparison_seed11.csv` is not used as a comparator: it "
        "does not include the feature order, experiment direction, or split manifest needed "
        "to establish an apples-to-apples comparison with the frozen six-column runs.",
        "",
        f"- Calibration: `{calibration_method}`.",
        f"- Seeds: `{', '.join(map(str, seeds))}`.",
        f"- Exact command: `{command}`.",
        f"- Output directory: `{output_dir}`.",
        "",
        "## Source validation stability",
        "",
        "| Direction | Model candidate | Mean accuracy at Macro-F1 threshold ± SD | Mean accuracy at accuracy-optimal threshold | Mean Macro-F1 ± SD | Mean attack recall | Mean FPR | FPR cap met in every seed |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for _, row in aggregates.sort_values(
        ["experiment", "model_family", "candidate"]
    ).iterrows():
        accuracy_at_cap = row["mean_accuracy_at_best_accuracy_threshold"]
        accuracy_at_cap_text = (
            f"{accuracy_at_cap:.4f}"
            if pd.notna(accuracy_at_cap)
            else "not met in every seed"
        )
        lines.append(
            f"| {row['experiment']} | {row['candidate']} | "
            f"{row['mean_accuracy']:.4f} ± {row['std_accuracy']:.4f} | "
            f"{accuracy_at_cap_text} | "
            f"{row['mean_macro_f1']:.4f} ± {row['std_macro_f1']:.4f} | "
            f"{row['mean_attack_recall']:.4f} | {row['mean_fpr']:.4f} | "
            f"{'yes' if row['all_seed_fprs_within_cap'] else 'no'} |"
        )
    lines.extend(["", "## Source-only selections", ""])
    for selection in selections:
        lines.append(
            f"- **{selection['experiment']}**: Extra Trees = "
            f"`{selection['models']['ExtraTrees'] or 'none met the cap'}`; "
            f"HistGradientBoosting = "
            f"`{selection['models']['HistGradientBoosting'] or 'none met the cap'}`; "
            f"best eligible overall = "
            f"`{selection['overall']['candidate'] if selection['overall'] else 'none'}`."
        )
        if selection["best_accuracy_candidate"]:
            best_accuracy = selection["best_accuracy_candidate"]
            lines.append(
                f"  Supplemental source-only accuracy leader under the same FPR cap: "
                f"`{best_accuracy['candidate']}` "
                f"(mean accuracy {best_accuracy['mean_source_accuracy_under_fpr_cap']:.4f})."
            )
    lines.extend(
        [
            "",
            "## Selected target results (exploratory)",
            "",
            "| Direction | Model candidate | Seed | Accuracy | Macro-F1 | Weighted-F1 | Attack recall | FPR | FNR | Inference ms/sample |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in target_rows:
        lines.append(
            f"| {row['experiment']} | {row['candidate']} | {row['seed']} | "
            f"{row['accuracy']:.4f} | {row['macro_f1']:.4f} | "
            f"{row['weighted_f1']:.4f} | {row['attack_recall']:.4f} | "
            f"{row['fpr']:.4f} | {row['fnr']:.4f} | "
            f"{row['inference_ms_per_sample']:.5f} |"
        )
    if len(frozen_target):
        lines.extend(
            [
                "",
                "Frozen Random Forest target results are shown for context only:",
                "",
                "| Direction | RF candidate | Seed | Accuracy | Macro-F1 | Attack recall | FPR |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for _, row in frozen_target.iterrows():
            lines.append(
                f"| {row['experiment']} | {row['class_weight_candidate']} | "
                f"{int(row['seed'])} | {row['accuracy']:.4f} | "
                f"{row['macro_f1']:.4f} | {row['attack_recall']:.4f} | "
                f"{row['fpr']:.4f} |"
            )
    lines.extend(
        [
            "",
            "## Reproducibility and limits",
            "",
            "Candidate configurations, source predictions, threshold sweeps, model bundles, "
            "split checks, per-class results, confusion matrices, and leakage audits are "
            "saved under this run directory. Extra Trees uses the frozen direction-specific "
            "Random Forest tree count, depth, leaf size, and feature-subsampling settings; "
            "HistGradientBoosting uses the predeclared 200-iteration, 31-leaf configuration. "
            "These are controlled comparisons, not an exhaustive hyperparameter search. "
            "No dataset archive was extracted or modified. Do not use the already-inspected "
            "target results as independent validation.",
            "",
        ]
    )
    report_path = output_dir / "reports" / "phase3_tree_comparison_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    docs_path = ROOT / "docs" / f"phase3_tree_comparison_{output_dir.name}.md"
    docs_path.write_text("\n".join(lines), encoding="utf-8")
    return docs_path


def run(
    seeds: list[int],
    output_dir: Path,
    frozen_run_dir: Path,
) -> dict:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty directory: {output_dir}")
    if seeds != list(DEFAULT_SEEDS):
        raise ValueError(f"This comparison is fixed to seeds {list(DEFAULT_SEEDS)}.")
    frozen_metrics_path = frozen_run_dir / "metrics" / "source_candidate_metrics.csv"
    frozen_config_path = frozen_run_dir / "run_config.json"
    if not frozen_metrics_path.is_file() or not frozen_config_path.is_file():
        raise FileNotFoundError(
            f"Frozen Random Forest comparison files are missing in {frozen_run_dir}."
        )
    frozen_rf_all = pd.read_csv(frozen_metrics_path)
    frozen_rf_all = _annotate_frozen_rf_accuracy(
        frozen_rf_all, frozen_run_dir
    )
    frozen_config = load_json(frozen_config_path)
    if frozen_config.get("seeds") != seeds:
        raise RuntimeError("Requested seeds do not match the frozen Random Forest run.")
    fpr_caps = {
        float(item["fpr_cap"]) for item in frozen_config["experiments"]
    }
    if fpr_caps != {FPR_CAP}:
        raise RuntimeError("The frozen Random Forest FPR cap differs from 5%.")
    archive_records = frozen_config.get("archive_records", {})
    for dataset in ("cic", "unsw"):
        record = archive_records.get(dataset, {})
        archive_path = Path(record.get("archive", ""))
        if (
            not archive_path.is_file()
            or archive_path.stat().st_size != record.get("bytes")
            or record.get("manifest_status") != "valid"
        ):
            raise RuntimeError(
                f"The {dataset} archive no longer matches the frozen run metadata."
            )

    for directory in (
        "metrics",
        "predictions",
        "trained_models",
        "training_configs",
        "leakage_audits",
        "confusion_matrices",
        "reports",
        "split_checks",
        "training_logs",
    ):
        (output_dir / directory).mkdir(parents=True, exist_ok=True)

    dataset_config = load_yaml(ROOT / "configs" / "dataset_config.yaml")
    experiment_config = load_yaml(ROOT / "configs" / "experiment_config.yaml")
    model_config = load_yaml(ROOT / "configs" / "model_config.yaml")
    mapping = load_mapping(str(ROOT / "configs" / "feature_mapping.yaml"))
    calibration_method = str(
        experiment_config.get("calibration", {}).get("method", "isotonic")
    )
    source_rows = []
    aggregate_frames = []
    selections = []
    split_audit_rows = []
    command = subprocess.list2cmdline(
        [
            sys.executable,
            *(["-B"] if sys.dont_write_bytecode else []),
            *sys.argv,
        ]
    )
    run_log = output_dir / "training_logs" / "tree_comparison.log"
    _log(f"Starting tree comparison using frozen RF run {frozen_run_dir}.", run_log)

    for experiment in ("E1", "E2"):
        spec = EXPERIMENTS[experiment]
        source_key = spec["source_role"]
        dataset_key = spec["source_dataset"]
        _log(f"Loading fixed source sample for {experiment}.", run_log)
        source_data = _load_role(
            source_key,
            dataset_key,
            dataset_config,
            experiment_config,
            mapping,
        )
        X, y, _ = source_data
        frozen_rf = frozen_rf_all.loc[
            frozen_rf_all["experiment"].astype(str) == experiment
        ].copy()
        if set(frozen_rf["seed"].astype(int)) != set(seeds):
            raise RuntimeError(f"Frozen RF rows are incomplete for {experiment}.")

        base_rf_parameters = (
            load_json(
                ROOT / "experiments" / "E1_baseline_v2" / "run_details.json"
            )["random_forest_parameters"]
            if experiment == "E1"
            else dict(model_config["baselines"]["random_forest"])
        )
        experiment_rows = []
        for seed in seeds:
            manifest_path = (
                frozen_run_dir
                / "split_manifests"
                / f"{experiment}_seed{seed}_source_splits.csv"
            )
            splits = _read_split_indices(manifest_path, X, y, seed)
            split_audit_rows.append(
                {
                    "experiment": experiment,
                    "seed": seed,
                    **{f"{name}_rows": len(indices) for name, indices in splits.items()},
                    "same_frozen_manifest": True,
                }
            )
            for family in ("ExtraTrees", "HistGradientBoosting"):
                for weight in WEIGHT_CANDIDATES:
                    _log(
                        f"Fitting {experiment}/{family}/{weight}/seed{seed}.",
                        run_log,
                    )
                    parameters = _model_parameters(
                        family, weight, seed, base_rf_parameters
                    )
                    row = _fit_candidate(
                        experiment,
                        family,
                        weight,
                        seed,
                        X,
                        y,
                        splits,
                        parameters,
                        calibration_method,
                        output_dir,
                    )
                    source_rows.append(row)
                    experiment_rows.append(row)
                    _log(
                        f"Finished {experiment}/{family}/{weight}/seed{seed}: "
                        f"Macro-F1={row['macro_f1']:.4f}, "
                        f"accuracy={row['accuracy']:.4f}, FPR={row['fpr']:.4f}.",
                        run_log,
                    )
        _write_csv(
            pd.DataFrame(
                [
                    item
                    for item in split_audit_rows
                    if item["experiment"] == experiment
                ]
            ),
            output_dir / "split_checks" / f"{experiment}_frozen_split_reuse.csv",
        )
        aggregate = _aggregate(experiment_rows, frozen_rf, seeds)
        aggregate_frames.append(aggregate)
        _write_csv(
            aggregate,
            output_dir / "metrics" / f"{experiment}_source_comparison_summary.csv",
        )
        selection = _select_candidates(aggregate, experiment)
        selections.append(selection)
        _log(
            f"{experiment} source selections: "
            f"ExtraTrees={selection['models']['ExtraTrees'] or 'none'}; "
            f"HistGradientBoosting="
            f"{selection['models']['HistGradientBoosting'] or 'none'}.",
            run_log,
        )
        _write_json(
            selection,
            output_dir / "metrics" / f"{experiment}_source_selection.json",
        )

    _write_csv(pd.DataFrame(source_rows), output_dir / "metrics" / "source_metrics.csv")
    _write_csv(
        pd.concat(aggregate_frames, ignore_index=True),
        output_dir / "metrics" / "source_comparison_all_models.csv",
    )

    # Target rows are not loaded until all model selections are finalized.
    target_rows = []
    for selection in selections:
        experiment = selection["experiment"]
        target_candidate_names = {
            value for value in selection["models"].values() if value is not None
        }
        if not target_candidate_names:
            continue
        spec = EXPERIMENTS[experiment]
        _log(
            f"All source selections complete; loading target diagnostics for {experiment}.",
            run_log,
        )
        target_data = _load_role(
            spec["target_role"],
            spec["target_dataset"],
            dataset_config,
            experiment_config,
            mapping,
        )
        for candidate in sorted(target_candidate_names):
            for seed in seeds:
                result = _evaluate_target(
                    experiment,
                    candidate,
                    seed,
                    target_data,
                    output_dir,
                )
                target_rows.append(result)
                _log(
                    f"Exploratory target {experiment}/{candidate}/seed{seed}: "
                    f"accuracy={result['accuracy']:.4f}, "
                    f"Macro-F1={result['macro_f1']:.4f}, FPR={result['fpr']:.4f}.",
                    run_log,
                )

    _write_csv(
        pd.DataFrame(target_rows),
        output_dir / "metrics" / "selected_target_metrics_exploratory.csv",
    )
    frozen_target_path = (
        frozen_run_dir / "metrics" / "selected_target_metrics_exploratory.csv"
    )
    frozen_target = (
        pd.read_csv(frozen_target_path)
        if frozen_target_path.is_file()
        else pd.DataFrame()
    )
    if len(target_rows):
        _write_csv(
            pd.DataFrame(target_rows),
            output_dir / "metrics" / "target_comparison_exploratory.csv",
        )

    report_path = _write_report(
        output_dir,
        seeds,
        selections,
        aggregate_frames,
        target_rows,
        frozen_target,
        command,
        calibration_method,
    )
    run_config = {
        "status": "completed",
        "phase": "Phase 3 Extra Trees and HistGradientBoosting comparison",
        "command": command,
        "seeds": seeds,
        "fpr_cap": FPR_CAP,
        "threshold_objective": "source Macro-F1",
        "calibration_method": calibration_method,
        "source_split_manifests": str(
            (frozen_run_dir / "split_manifests").resolve()
        ),
        "frozen_random_forest_run": str(frozen_run_dir.resolve()),
        "frozen_rf_source_results_used_for_comparison": str(
            frozen_metrics_path.resolve()
        ),
        "selections": selections,
        "target_evaluation": "exploratory only; after all source selections",
        "target_labels_used_for_selection": False,
        "dataset_archives_extracted_or_modified": False,
        "archive_records": archive_records,
        "report_path": str(report_path.resolve()),
        "git_commit": git_commit_hash(),
        "package_versions": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "pandas", "scikit-learn", "joblib")
        },
    }
    _write_json(run_config, output_dir / "run_config.json")
    return run_config


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare Extra Trees and HistGradientBoosting using frozen Phase 3 splits."
        )
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS)
    )
    parser.add_argument(
        "--frozen-run-dir",
        default=str(
            ROOT / "results" / "phase3" / "stability" / "20261126T090219424004Z"
        ),
    )
    parser.add_argument("--output-dir", default="")
    args = parser.parse_args()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else ROOT / "results" / "phase3" / "tree_comparison" / timestamp
    )
    result = run(args.seeds, output_dir, Path(args.frozen_run_dir))
    print(f"Tree comparison complete. Report: {result['report_path']}")
    for selection in result["selections"]:
        print(
            f"{selection['experiment']}: ExtraTrees="
            f"{selection['models']['ExtraTrees'] or 'none'}; "
            "HistGradientBoosting="
            f"{selection['models']['HistGradientBoosting'] or 'none'}."
        )


if __name__ == "__main__":
    main()

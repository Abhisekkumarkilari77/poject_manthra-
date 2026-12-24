"""Reproduce the two CIC-IDS2017/UNSW-NB15 baseline transfer directions."""

import argparse
import copy
import importlib.metadata
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_pair import (  # noqa: E402
    EXPERIMENTS,
    baseline_rf_parameters,
    load_harmonised_data,
    prepare_source_system,
)
from src.data.feature_mapping import (  # noqa: E402
    harmonised_feature_columns,
    load_mapping,
    required_raw_columns,
    resolve_common_features,
)
from src.utils.io import git_commit_hash, load_json, load_yaml, save_json  # noqa: E402
from src.utils.leakage import (  # noqa: E402
    DataSplit,
    audit,
    leakage_report,
    reset_audit,
)
from src.utils.seed import set_seed  # noqa: E402


PHASE2_EXPERIMENTS = {
    "E1": {
        "repository_experiment": "E1",
        "source_key": "cic",
        "target_key": "unsw_test",
    },
    "E2": {
        "repository_experiment": "E3",
        "source_key": "unsw_train",
        "target_key": "cic",
    },
}


def _append_rows(path: Path, rows: list[dict]) -> None:
    """Append result rows while preserving all previous runs."""
    new_rows = pd.DataFrame(rows)
    if path.is_file():
        old_rows = pd.read_csv(path)
        new_rows = pd.concat([old_rows, new_rows], ignore_index=True, sort=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_rows.to_csv(path, index=False)


def _archive_fingerprint(ds_key: str, dataset_cfg: dict, manifest: dict) -> dict:
    """Require a previously audited, checksum-bearing archive for this dataset."""
    record = manifest.get(ds_key)
    if not record:
        raise RuntimeError(
            f"No archive audit exists for '{ds_key}'. Run "
            "'python -m src.data.validation_cli --all --archive-only' first."
        )
    if record.get("status") != "valid":
        raise RuntimeError(
            f"Dataset '{ds_key}' archive is not valid: "
            f"{record.get('error') or record.get('integrity_check')}"
        )
    digest = record.get("sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        raise RuntimeError(
            f"Dataset '{ds_key}' has no SHA-256 checksum. Rerun the archive "
            "audit without --skip-sha256."
        )

    configured_path = Path(dataset_cfg["datasets"][ds_key]["dir"]).resolve()
    audited_path = Path(record["archive"]).resolve()
    if configured_path != audited_path:
        raise RuntimeError(
            f"Archive audit path for '{ds_key}' does not match the configured path."
        )
    if not configured_path.is_file() or configured_path.stat().st_size != record.get("bytes"):
        raise RuntimeError(
            f"Dataset '{ds_key}' archive is missing or changed size since its audit."
        )

    return {
        "archive": str(configured_path),
        "bytes": int(record["bytes"]),
        "sha256": digest,
        "integrity_check": record["integrity_check"],
    }


def _package_versions() -> dict:
    names = ("numpy", "pandas", "scikit-learn", "joblib", "stream-unzip")
    return {name: importlib.metadata.version(name) for name in names}


def _run_experiment(
    experiment: str,
    seed: int,
    run_id: str,
    command: list[str],
    dataset_cfg: dict,
    experiment_cfg: dict,
    model_cfg: dict,
    mapping: dict,
    archive_manifest: dict,
    output_root: Path,
) -> tuple[dict | None, list[dict], list[dict]]:
    spec = PHASE2_EXPERIMENTS[experiment]
    repository_experiment = spec["repository_experiment"]
    expected_pair = EXPERIMENTS[repository_experiment]
    canonical_source = "unsw" if spec["source_key"].startswith("unsw_") else spec["source_key"]
    canonical_target = "unsw" if spec["target_key"].startswith("unsw_") else spec["target_key"]
    if (canonical_source, canonical_target) != expected_pair:
        raise RuntimeError(
            f"Phase 2 {experiment} direction does not match repository experiment "
            f"{repository_experiment}: {canonical_source}->{canonical_target}."
        )

    frozen_rf_parameters = (
        baseline_rf_parameters(required=True) if experiment == "E1" else None
    )
    archive_checksums = {
        ds: _archive_fingerprint(ds, dataset_cfg, archive_manifest)
        for ds in (canonical_source, canonical_target)
    }
    features = resolve_common_features(
        mapping, [canonical_source, canonical_target], allow_unverified=False
    )
    if not features:
        raise RuntimeError(f"No verified shared features are available for {experiment}.")

    source_key = spec["source_key"]
    target_key = spec["target_key"]
    source_members = (
        dataset_cfg["datasets"]["unsw"].get("source_archive_members")
        if source_key == "unsw_train"
        else dataset_cfg["datasets"]["cic"].get("archive_members")
    )
    target_members = (
        dataset_cfg["datasets"]["unsw"].get("target_archive_members")
        if target_key == "unsw_test"
        else dataset_cfg["datasets"]["cic"].get("archive_members")
    )
    features_by_dataset = {source_key: features, target_key: features}
    aliases = {source_key: canonical_source, target_key: canonical_target}
    member_filters = {source_key: source_members, target_key: target_members}
    dataset_keys = list(dict.fromkeys((source_key, target_key)))

    config_path = output_root / "experiment_configs" / f"{experiment}_seed{seed}_{run_id}.json"
    log_path = output_root / "run_logs" / f"{experiment}_seed{seed}_{run_id}.log"
    config = {
        "status": "running",
        "phase": "Phase 2 baseline reproduction",
        "experiment": experiment,
        "repository_experiment": repository_experiment,
        "source": canonical_source,
        "target": canonical_target,
        "source_role_key": source_key,
        "target_role_key": target_key,
        "seed": seed,
        "run_id": run_id,
        "command": command,
        "git_commit": git_commit_hash(),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": {
            ds: {
                "name": dataset_cfg["datasets"][ds]["name"],
                "archive": archive_checksums[ds],
                "members": member_filters[key],
                "label_column": dataset_cfg["datasets"][ds]["label_col"],
            }
            for key, ds in ((source_key, canonical_source), (target_key, canonical_target))
        },
        "seed_configuration": [seed],
        "sampling": {
            "max_rows_per_dataset": experiment_cfg.get("max_rows_per_dataset"),
            "sampler": "existing seeded reservoir sampler",
        },
        "source_validation": {
            "validation_fraction": experiment_cfg.get("val_size", 0.2),
            "grouping": "identical harmonized feature rows remain in one partition",
            "threshold_objective": experiment_cfg.get(
                "threshold_objective", "macro_f1"
            ),
            "source_fpr_cap": experiment_cfg.get("source_fpr_cap"),
            "target_test_labels_used_for_selection": False,
        },
        "feature_mapping": {
            "base_features": features,
            "model_features": harmonised_feature_columns(features, "legacy"),
            "source_raw_columns": required_raw_columns(
                mapping, canonical_source, features
            ),
            "target_raw_columns": required_raw_columns(
                mapping, canonical_target, features
            ),
            "feature_set": "legacy",
            "feature_selection_fitted_on_target": False,
        },
        "preprocessing": {
            "imputation": "median for numeric; most_frequent for categorical",
            "numeric_scaling": "RobustScaler",
            "categorical_encoding": "OrdinalEncoder; unknown values map to -1",
            "fit_role": "source_train only",
        },
        "model_configuration": copy.deepcopy(
            frozen_rf_parameters
            if frozen_rf_parameters is not None
            else model_cfg["baselines"]["random_forest"]
        ),
        "model_parameter_source": (
            "experiments/E1_baseline_v2/run_details.json"
            if frozen_rf_parameters is not None
            else "configs/model_config.yaml"
        ),
        "experiment_configuration": copy.deepcopy(experiment_cfg),
        "calibration": copy.deepcopy(experiment_cfg.get("calibration", {})),
        "package_versions": _package_versions(),
        "output_paths": {
            "config": str(config_path),
            "log": str(log_path),
        },
    }
    save_json(config, config_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_lines = [
        f"Experiment {experiment} started at {config['started_utc']}",
        f"Command: {' '.join(command)}",
        f"Direction: {canonical_source} -> {canonical_target}",
        f"Seed: {seed}",
        f"Base features: {features}",
        f"Archive fingerprints: {json.dumps(archive_checksums, sort_keys=True)}",
    ]
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    try:
        run_cfg = copy.deepcopy(experiment_cfg)
        run_cfg["test_size_within"] = 0.0
        run_cfg["risk"]["shift_validation"] = False

        set_seed(seed)
        log_lines.append("Loading configured source and target CSV members.")
        log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
        load_started = time.perf_counter()
        data = load_harmonised_data(
            dataset_keys,
            run_cfg,
            dataset_cfg,
            mapping,
            synthetic=False,
            seed=seed,
            feature_set="legacy",
            features_by_dataset=features_by_dataset,
            archive_members_by_dataset=member_filters,
            dataset_aliases=aliases,
        )
        data_load_time_s = time.perf_counter() - load_started
        log_lines.append(f"Data loading completed in {data_load_time_s:.3f}s.")
        log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

        X_source, y_source, source_categories = data[source_key]
        X_source = X_source.loc[:, harmonised_feature_columns(features, "legacy")].copy()
        X_source.attrs["source_groups"] = pd.util.hash_pandas_object(
            X_source, index=False
        ).to_numpy()
        source_counts = data[source_key][0].attrs.get("source_member_counts", {})

        X_target, y_target, target_categories = data[target_key]
        X_target = X_target.loc[:, harmonised_feature_columns(features, "legacy")].copy()
        target_counts = data[target_key][0].attrs.get("source_member_counts", {})

        reset_audit()
        training_started = time.perf_counter()
        bundle = prepare_source_system(
            canonical_source,
            X_source,
            y_source,
            source_categories,
            seed=seed,
            exp_cfg=run_cfg,
            model_cfg=model_cfg,
            run_baselines=False,
            tune=False,
            save_models=False,
            processed_root=str(output_root / "processed"),
            rf_params_override=frozen_rf_parameters,
            artifact_tag=f"phase2_{experiment}_seed{seed}_{run_id}",
        )
        training_time_s = time.perf_counter() - training_started
        log_lines.append(f"Source-only training completed in {training_time_s:.3f}s.")
        log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

        target_split = DataSplit(
            name=f"phase2_{experiment}_target_test",
            role="target_test",
            X=None,
            y=np.asarray(y_target),
            raw=X_target,
        )
        audit("final_evaluation", target_split)
        inference_started = time.perf_counter()
        decision = bundle["system"].decide(target_split.raw)
        inference_time_s = time.perf_counter() - inference_started

        predicted = np.asarray(decision["label"], dtype=int)
        probabilities = np.asarray(decision["p"], dtype=float)
        actual = np.asarray(y_target, dtype=int)
        threshold = float(bundle["system"].cfg.threshold)
        tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
        precision, recall, f1, support = precision_recall_fscore_support(
            actual, predicted, labels=[0, 1], zero_division=0
        )
        cm_path = output_root / "confusion_matrices" / f"{experiment}_seed{seed}_{run_id}.csv"
        cm_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            [[tn, fp], [fn, tp]],
            index=["actual_benign", "actual_attack"],
            columns=["predicted_benign", "predicted_attack"],
        ).to_csv(cm_path)

        leakage_path = (
            output_root
            / "run_logs"
            / f"{experiment}_seed{seed}_{run_id}_leakage_audit.json"
        )
        if not leakage_report(leakage_path):
            raise RuntimeError(f"Leakage audit failed; inspect {leakage_path}.")

        per_class_rows = [
            {
                "experiment": experiment,
                "repository_experiment": repository_experiment,
                "seed": seed,
                "run_id": run_id,
                "source": canonical_source,
                "target": canonical_target,
                "class_label": class_label,
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, class_label in enumerate(("Benign", "Attack"))
        ]
        per_class_path = output_root / "per_class_metrics.csv"
        _append_rows(per_class_path, per_class_rows)

        predictions_path = (
            output_root / "predictions" / f"{experiment}_seed{seed}_{run_id}.csv"
        )
        predictions_path.parent.mkdir(parents=True, exist_ok=True)
        categories = (
            pd.Series(target_categories).reset_index(drop=True).astype(str)
            if target_categories is not None
            else pd.Series([""] * len(actual))
        )
        pd.DataFrame(
            {
                "actual_label": actual,
                "predicted_label": predicted,
                "attack_probability": probabilities,
                "attack_category": categories,
            }
        ).to_csv(predictions_path, index=False)

        category_rows = []
        if target_categories is not None:
            category_values = categories.to_numpy()
            attack_mask = actual == 1
            for category in sorted(np.unique(category_values[attack_mask])):
                mask = attack_mask & (category_values == category)
                support_count = int(mask.sum())
                detected = int((predicted[mask] == 1).sum())
                category_rows.append(
                    {
                        "experiment": experiment,
                        "repository_experiment": repository_experiment,
                        "seed": seed,
                        "run_id": run_id,
                        "source": canonical_source,
                        "target": canonical_target,
                        "attack_category": category,
                        "support": support_count,
                        "detected": detected,
                        "missed": support_count - detected,
                        "attack_recall": detected / support_count,
                    }
                )
        if category_rows:
            _append_rows(output_root / "attack_category_recall.csv", category_rows)

        model_path = output_root / "models" / f"{experiment}_seed{seed}_{run_id}.joblib"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle["system"], model_path, compress=3)

        metrics = {
            "status": "completed",
            "experiment": experiment,
            "repository_experiment": repository_experiment,
            "run_id": run_id,
            "seed": seed,
            "source": canonical_source,
            "target": canonical_target,
            "source_rows": int(len(y_source)),
            "source_train_rows": int(len(bundle["s_train"].y)),
            "source_validation_rows": int(len(bundle["s_val"].y)),
            "target_rows": int(len(actual)),
            "target_benign_rows": int((actual == 0).sum()),
            "target_attack_rows": int((actual == 1).sum()),
            "source_member_counts": source_counts,
            "target_member_counts": target_counts,
            "features": bundle["s_train"].raw.columns.tolist(),
            "threshold": threshold,
            "source_threshold_objective": run_cfg.get(
                "threshold_objective", "macro_f1"
            ),
            "source_fpr_cap": run_cfg.get("source_fpr_cap"),
            "accuracy": float(accuracy_score(actual, predicted)),
            "macro_f1": float(f1_score(actual, predicted, average="macro", zero_division=0)),
            "weighted_f1": float(
                f1_score(actual, predicted, average="weighted", zero_division=0)
            ),
            "attack_recall": float(recall[1]),
            "attack_precision": float(precision[1]),
            "fpr": float(fp / max(fp + tn, 1)),
            "fnr": float(fn / max(fn + tp, 1)),
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
            "data_load_time_s": float(data_load_time_s),
            "training_time_s": float(training_time_s),
            "inference_time_s": float(inference_time_s),
            "inference_ms_per_sample": float(
                inference_time_s * 1000 / max(len(actual), 1)
            ),
            "inference_timing_scope": "full QACS-IDS decide() over target rows, one batch",
            "confusion_matrix_path": str(cm_path),
            "per_class_metrics_path": str(per_class_path),
            "prediction_path": str(predictions_path),
            "model_path": str(model_path),
            "leakage_audit_path": str(leakage_path),
            "leakage_audit_passed": True,
            "source_archive_sha256": archive_checksums[canonical_source]["sha256"],
            "target_archive_sha256": archive_checksums[canonical_target]["sha256"],
        }
        _append_rows(output_root / "baseline_results.csv", [metrics])

        config.update(
            {
                "status": "completed",
                "completed_utc": datetime.now(timezone.utc).isoformat(),
                "resolved_source_threshold": threshold,
                "model_parameters": bundle["system"].clf.get_params(),
                "preprocessor_parameters": bundle["system"].pre.inner.get_params(),
                "risk_configuration": {
                    "weights": bundle["system"].cfg.weights,
                    "tau": bundle["system"].cfg.tau,
                    "tau_e": bundle["system"].cfg.tau_e,
                },
                "data_load_time_s": data_load_time_s,
                "training_time_s": training_time_s,
                "inference_time_s": inference_time_s,
                "source_rows": len(y_source),
                "source_train_rows": len(bundle["s_train"].y),
                "source_validation_rows": len(bundle["s_val"].y),
                "target_rows": len(actual),
                "target_member_counts": target_counts,
                "outputs": {
                    "confusion_matrix": str(cm_path),
                    "per_class_metrics": str(per_class_path),
                    "predictions": str(predictions_path),
                    "model": str(model_path),
                    "leakage_audit": str(leakage_path),
                },
            }
        )
        save_json(config, config_path)
        log_lines.extend(
            [
                f"Completed: {datetime.now(timezone.utc).isoformat()}",
                f"Training time (preprocessing, RF, calibration, risk fit): {training_time_s:.3f}s",
                f"Inference time (full QACS-IDS): {inference_time_s:.3f}s",
                f"Metrics: accuracy={metrics['accuracy']:.6f}, macro_f1={metrics['macro_f1']:.6f}, "
                f"weighted_f1={metrics['weighted_f1']:.6f}, attack_recall={metrics['attack_recall']:.6f}, "
                f"FPR={metrics['fpr']:.6f}, FNR={metrics['fnr']:.6f}",
                f"Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}",
                f"Leakage audit: passed ({leakage_path})",
            ]
        )
        log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
        return metrics, per_class_rows, category_rows
    except Exception:
        error = traceback.format_exc()
        config.update(
            {
                "status": "failed",
                "completed_utc": datetime.now(timezone.utc).isoformat(),
                "error": error,
            }
        )
        save_json(config, config_path)
        log_lines.extend(
            [
                f"Failed: {datetime.now(timezone.utc).isoformat()}",
                error,
            ]
        )
        log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
        failure_row = {
            "status": "failed",
            "experiment": experiment,
            "repository_experiment": repository_experiment,
            "run_id": run_id,
            "seed": seed,
            "source": canonical_source,
            "target": canonical_target,
            "error": error,
        }
        _append_rows(output_root / "baseline_results.csv", [failure_row])
        return None, [], []


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce Phase 2 E1/E2 cross-dataset baselines without overwriting prior runs."
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=sorted(PHASE2_EXPERIMENTS),
        default=["E1", "E2"],
    )
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--datasets-config", default="configs/dataset_config.yaml")
    parser.add_argument("--experiment-config", default="configs/experiment_config.yaml")
    parser.add_argument("--model-config", default="configs/model_config.yaml")
    parser.add_argument("--feature-mapping", default="configs/feature_mapping.yaml")
    parser.add_argument(
        "--archive-manifest",
        default="results/reports/dataset_manifest.json",
    )
    parser.add_argument("--output-root", default="results/phase2")
    args = parser.parse_args()

    output_root = Path(args.output_root)
    for subdirectory in (
        "experiment_configs",
        "run_logs",
        "confusion_matrices",
        "predictions",
        "models",
    ):
        (output_root / subdirectory).mkdir(parents=True, exist_ok=True)

    command = [sys.executable, *sys.argv]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dataset_cfg = load_yaml(args.datasets_config)
    experiment_cfg = load_yaml(args.experiment_config)
    model_cfg = load_yaml(args.model_config)
    mapping = load_mapping(args.feature_mapping)
    archive_manifest = load_json(args.archive_manifest)

    failures = []
    for experiment in args.experiments:
        try:
            metrics, _, _ = _run_experiment(
                experiment,
                args.seed,
                run_id,
                command,
                dataset_cfg,
                experiment_cfg,
                model_cfg,
                mapping,
                archive_manifest,
                output_root,
            )
        except Exception:
            error = traceback.format_exc()
            log_path = (
                output_root
                / "run_logs"
                / f"{experiment}_seed{args.seed}_{run_id}.log"
            )
            config_path = (
                output_root
                / "experiment_configs"
                / f"{experiment}_seed{args.seed}_{run_id}.json"
            )
            log_path.write_text(
                f"Experiment {experiment} failed before execution.\n"
                f"Command: {' '.join(command)}\n{error}",
                encoding="utf-8",
            )
            save_json(
                {
                    "status": "failed_preflight",
                    "phase": "Phase 2 baseline reproduction",
                    "experiment": experiment,
                    "seed": args.seed,
                    "run_id": run_id,
                    "command": command,
                    "error": error,
                    "log": str(log_path),
                },
                config_path,
            )
            _append_rows(
                output_root / "baseline_results.csv",
                [
                    {
                        "status": "failed_preflight",
                        "experiment": experiment,
                        "run_id": run_id,
                        "seed": args.seed,
                        "error": error,
                    }
                ],
            )
            metrics = None
        if metrics is None:
            failures.append(experiment)

    if failures:
        raise SystemExit(
            f"Baseline reproduction failed for: {', '.join(failures)}. "
            f"See {output_root / 'run_logs'}."
        )

    print(
        f"Completed Phase 2 baseline runs: {', '.join(args.experiments)} "
        f"(seed={args.seed}, run_id={run_id})."
    )
    print(f"Results: {output_root / 'baseline_results.csv'}")


if __name__ == "__main__":
    main()

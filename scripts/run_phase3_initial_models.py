"""Train the first Phase 3 class-weight candidates on the frozen E1/E2 setup."""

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
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_pair import (  # noqa: E402
    analyze_thresholds,
    baseline_rf_parameters,
    load_harmonised_data,
    prepare_source_system,
)
from src.data.feature_mapping import (  # noqa: E402
    harmonised_feature_columns,
    load_mapping,
    resolve_common_features,
)
from src.data.preprocessing import source_splits  # noqa: E402
from src.utils.io import git_commit_hash, load_json, load_yaml  # noqa: E402
from src.utils.leakage import (  # noqa: E402
    DataSplit,
    audit,
    leakage_report,
    reset_audit,
)
from src.utils.seed import set_seed  # noqa: E402

CLASS_WEIGHT_CANDIDATES = ("unweighted", "balanced", "balanced_subsample")
PHASE3_EXPERIMENTS = {
    "E1": {"source_key": "cic", "target_key": "unsw_test"},
    "E2": {"source_key": "unsw_train", "target_key": "cic"},
}
CLASS_WEIGHT_VALUES = {
    "unweighted": None,
    "balanced": "balanced",
    "balanced_subsample": "balanced_subsample",
}
BASELINE_REFERENCE_IDS = {
    "E1": "20261126T051221890637Z",
    "E2": "20261126T050313943120Z",
}


def _write_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _log(message: str, path: Path | None = None) -> None:
    timestamped = f"{datetime.now(timezone.utc).isoformat()} {message}"
    print(timestamped, flush=True)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(timestamped + "\n")


def _metric_row(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> tuple[dict, np.ndarray]:
    actual = np.asarray(y_true, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=float)
    predicted = (probabilities >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    precision, recall, class_f1, support = precision_recall_fscore_support(
        actual, predicted, labels=[0, 1], zero_division=0
    )
    row = {
        "rows": int(len(actual)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(actual, predicted, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(actual, predicted, average="weighted", zero_division=0)
        ),
        "benign_precision": float(precision[0]),
        "benign_recall": float(recall[0]),
        "attack_precision": float(precision[1]),
        "attack_recall": float(recall[1]),
        "fpr": float(fp / max(int(fp + tn), 1)),
        "fnr": float(fn / max(int(fn + tp), 1)),
        "roc_auc": float(roc_auc_score(actual, probabilities)),
        "pr_auc": float(average_precision_score(actual, probabilities)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    per_class = [
        {
            "class_label": name,
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(class_f1[index]),
            "support": int(support[index]),
        }
        for index, name in enumerate(("Benign", "Attack"))
    ]
    return row, np.asarray(per_class, dtype=object)


def _candidate_parameters(base_parameters: dict, candidate: str, seed: int) -> dict:
    if candidate not in CLASS_WEIGHT_VALUES:
        raise ValueError(f"Unknown class-weight candidate: {candidate}")
    parameters = dict(base_parameters)
    parameters["class_weight"] = CLASS_WEIGHT_VALUES[candidate]
    parameters["random_state"] = int(seed)
    parameters["n_jobs"] = 1
    return parameters


def _select_validation_candidate(
    validation_rows: list[dict], fpr_cap: float
) -> str:
    eligible = [
        row for row in validation_rows if float(row["fpr"]) <= float(fpr_cap)
    ]
    if not eligible:
        raise RuntimeError(
            f"No Phase 3 candidate met the source-validation FPR cap of {fpr_cap:.3%}."
        )
    selected = sorted(
        eligible,
        key=lambda row: (
            -float(row["macro_f1"]),
            -float(row["attack_recall"]),
            float(row["fpr"]),
            str(row["class_weight_candidate"]),
        ),
    )[0]
    return str(selected["class_weight_candidate"])


def _archive_preflight(
    dataset_config: dict, manifest: dict, output_dir: Path
) -> dict:
    records = {}
    rows = []
    for key in ("cic", "unsw", "ton"):
        dataset = dataset_config["datasets"][key]
        record = manifest.get(key, {})
        archive_path = ROOT / dataset["dir"]
        current_bytes = archive_path.stat().st_size if archive_path.is_file() else None
        expected_bytes = record.get("bytes")
        status = str(record.get("status", "missing"))
        digest = record.get("sha256")
        ready = (
            key in {"cic", "unsw"}
            and status == "valid"
            and current_bytes == expected_bytes
            and isinstance(digest, str)
            and len(digest) == 64
        )
        rows.append(
            {
                "dataset_key": key,
                "dataset": dataset["name"],
                "archive": str(archive_path.resolve()),
                "current_bytes": current_bytes,
                "manifest_bytes": expected_bytes,
                "manifest_sha256": digest or "",
                "integrity_check": record.get("integrity_check", "not_recorded"),
                "manifest_status": status,
                "used_for_initial_training": key in {"cic", "unsw"},
                "ready": bool(ready),
                "error": record.get("error") or "",
            }
        )
        records[key] = {
            "archive": str(archive_path.resolve()),
            "bytes": current_bytes,
            "sha256": digest,
            "integrity_check": record.get("integrity_check"),
            "manifest_status": status,
        }
    _write_csv(pd.DataFrame(rows), output_dir / "dataset_inventory" / "archive_integrity.csv")
    failed = [row for row in rows if row["used_for_initial_training"] and not row["ready"]]
    if failed:
        raise RuntimeError(
            "CIC-IDS2017 and UNSW-NB15 must both have valid recorded archive "
            "integrity and matching byte sizes before training."
        )
    return records


def _save_dataset_inventory(
    dataset: str,
    role: str,
    X: pd.DataFrame,
    y: np.ndarray,
    member_counts: dict,
    dataset_info: dict,
    archive_record: dict,
    output_dir: Path,
) -> None:
    inventory = {
        "dataset": dataset_info["name"],
        "dataset_key": dataset,
        "role": role,
        "sample_rows": int(len(X)),
        "feature_count": int(X.shape[1]),
        "benign_rows": int((np.asarray(y) == 0).sum()),
        "attack_rows": int((np.asarray(y) == 1).sum()),
        "members": json.dumps(member_counts, sort_keys=True),
        "archive": archive_record["archive"],
        "archive_bytes": archive_record["bytes"],
        "archive_sha256": archive_record["sha256"],
    }
    inventory_path = output_dir / "dataset_inventory" / "dataset_inventory.csv"
    old_inventory = (
        pd.read_csv(inventory_path).to_dict(orient="records")
        if inventory_path.is_file()
        else []
    )
    old_inventory.append(inventory)
    _write_csv(pd.DataFrame(old_inventory), inventory_path)

    schema_rows = []
    missing_rows = []
    summary_rows = []
    for feature in X.columns:
        values = pd.to_numeric(X[feature], errors="coerce")
        valid = values.replace([np.inf, -np.inf], np.nan).dropna()
        schema_rows.append(
            {
                "dataset": dataset,
                "role": role,
                "feature": feature,
                "dtype": str(X[feature].dtype),
            }
        )
        missing_rows.append(
            {
                "dataset": dataset,
                "role": role,
                "feature": feature,
                "missing_or_nonfinite_count": int(len(X) - len(valid)),
                "missing_or_nonfinite_pct": 100 * (len(X) - len(valid)) / max(len(X), 1),
            }
        )
        summary_rows.append(
            {
                "dataset": dataset,
                "role": role,
                "feature": feature,
                "count": int(len(valid)),
                "mean": float(valid.mean()) if len(valid) else np.nan,
                "std": float(valid.std(ddof=0)) if len(valid) else np.nan,
                "min": float(valid.min()) if len(valid) else np.nan,
                "median": float(valid.median()) if len(valid) else np.nan,
                "max": float(valid.max()) if len(valid) else np.nan,
                "unique_values": int(valid.nunique()),
            }
        )
    for filename, rows in (
        ("dataset_schema.csv", schema_rows),
        ("dataset_missing_values.csv", missing_rows),
        ("dataset_feature_summary.csv", summary_rows),
    ):
        path = output_dir / "dataset_inventory" / filename
        previous = pd.read_csv(path).to_dict(orient="records") if path.is_file() else []
        _write_csv(pd.DataFrame(previous + rows), path)

    class_path = output_dir / "dataset_inventory" / "dataset_class_distribution.csv"
    class_rows = pd.read_csv(class_path).to_dict(orient="records") if class_path.is_file() else []
    class_rows.extend(
        [
            {
                "dataset": dataset,
                "role": role,
                "class_label": name,
                "count": int((np.asarray(y) == value).sum()),
                "percentage": 100 * float((np.asarray(y) == value).mean()),
            }
            for value, name in ((0, "Benign"), (1, "Attack"))
        ]
    )
    _write_csv(pd.DataFrame(class_rows), class_path)
    duplicates_path = output_dir / "dataset_inventory" / "dataset_duplicate_analysis.csv"
    duplicate_rows = (
        pd.read_csv(duplicates_path).to_dict(orient="records")
        if duplicates_path.is_file()
        else []
    )
    duplicate_rows.append(
        {
            "dataset": dataset,
            "role": role,
            "rows": int(len(X)),
            "duplicate_feature_rows": int(X.duplicated().sum()),
            "unique_feature_rows": int(X.drop_duplicates().shape[0]),
        }
    )
    _write_csv(pd.DataFrame(duplicate_rows), duplicates_path)


def _sample_metadata(X: pd.DataFrame, dataset: str, role: str) -> pd.DataFrame:
    ids = X.attrs.get("source_sample_ids")
    members = X.attrs.get("source_member_names")
    row_numbers = X.attrs.get("source_row_numbers")
    if ids is None or members is None or row_numbers is None:
        raise RuntimeError(
            f"Archive row provenance was not preserved for {dataset} ({role})."
        )
    groups = X.attrs.get("source_groups")
    if groups is None:
        groups = pd.util.hash_pandas_object(X, index=False).to_numpy()
    return pd.DataFrame(
        {
            "dataset": dataset,
            "role": role,
            "sample_index": np.arange(len(X), dtype=np.int64),
            "sample_id": ids,
            "archive_member": members,
            "source_row_number": row_numbers,
            "duplicate_group_hash": np.asarray(groups, dtype=np.uint64),
        }
    )


def _prepare_direction(
    experiment: str,
    seed: int,
    output_dir: Path,
    dataset_config: dict,
    experiment_config: dict,
    model_config: dict,
    mapping: dict,
    archive_records: dict,
    log_path: Path,
) -> dict:
    spec = PHASE3_EXPERIMENTS[experiment]
    source_key, target_key = spec["source_key"], spec["target_key"]
    source_dataset = "unsw" if source_key.startswith("unsw_") else source_key
    target_dataset = "unsw" if target_key.startswith("unsw_") else target_key
    features = resolve_common_features(mapping, [source_dataset, target_dataset])
    if features != ["flow_duration_s", "fwd_packets", "bwd_packets"]:
        raise RuntimeError(
            "Phase 3 requires the same verified three primitive common features "
            f"as Phase 2; mapping resolved {features}."
        )
    model_features = harmonised_feature_columns(features, "legacy")

    role_members = {
        source_key: (
            dataset_config["datasets"]["unsw"]["source_archive_members"]
            if source_key == "unsw_train"
            else dataset_config["datasets"]["cic"]["archive_members"]
        ),
        target_key: (
            dataset_config["datasets"]["unsw"]["target_archive_members"]
            if target_key == "unsw_test"
            else dataset_config["datasets"]["cic"]["archive_members"]
        ),
    }
    aliases = {source_key: source_dataset, target_key: target_dataset}
    run_cfg = copy.deepcopy(experiment_config)
    run_cfg["test_size_within"] = 0.0
    run_cfg["risk"] = {
        **run_cfg.get("risk", {}),
        "shift_validation": False,
    }
    _log(
        f"Loading archive members for {experiment}: {source_dataset} -> {target_dataset}.",
        log_path,
    )
    load_started = time.perf_counter()
    data = load_harmonised_data(
        list(dict.fromkeys((source_key, target_key))),
        run_cfg,
        dataset_config,
        mapping,
        seed=seed,
        feature_set="legacy",
        features_by_dataset={source_key: features, target_key: features},
        archive_members_by_dataset=role_members,
        dataset_aliases=aliases,
        include_source_row=True,
        write_sampling_report=False,
    )
    _log(
        f"Archive read and feature harmonization completed in "
        f"{time.perf_counter() - load_started:.1f}s.",
        log_path,
    )
    source_X, source_y, _ = data[source_key]
    target_X, target_y, target_categories = data[target_key]
    source_X = source_X.loc[:, model_features].copy()
    target_X = target_X.loc[:, model_features].copy()
    if source_X.attrs.get("source_sample_ids") is None:
        raise RuntimeError(f"{experiment} source sample IDs are missing.")
    if target_X.attrs.get("source_sample_ids") is None:
        raise RuntimeError(f"{experiment} target sample IDs are missing.")
    source_X.attrs["source_groups"] = pd.util.hash_pandas_object(
        source_X, index=False
    ).to_numpy()
    target_X.attrs["source_groups"] = pd.util.hash_pandas_object(
        target_X, index=False
    ).to_numpy()
    if source_X.columns.tolist() != target_X.columns.tolist():
        raise RuntimeError(f"{experiment} source and target feature ordering differs.")

    val_size = float(experiment_config.get("val_size", 0.2))
    train_idx, val_idx = source_splits(
        source_X,
        np.asarray(source_y, dtype=np.int64),
        seed=seed,
        val_size=val_size,
        groups=source_X.attrs["source_groups"],
    )
    train_mask = np.zeros(len(source_X), dtype=bool)
    train_mask[train_idx] = True
    validation_mask = np.zeros(len(source_X), dtype=bool)
    validation_mask[val_idx] = True
    source_manifest = _sample_metadata(source_X, source_dataset, "source_train")
    source_manifest.loc[~train_mask, "role"] = "source_validation"
    source_manifest["label"] = np.asarray(source_y, dtype=np.int64)
    source_manifest["split_seed"] = int(seed)
    _write_csv(
        source_manifest,
        output_dir / "split_manifests" / f"{experiment}_source_splits.csv",
    )
    target_manifest = _sample_metadata(target_X, target_dataset, "target_test")
    target_manifest["split_seed"] = int(seed)
    _write_csv(
        target_manifest,
        output_dir / "split_manifests" / f"{experiment}_target_samples.csv",
    )
    _log(
        f"Prepared {len(train_idx):,} source-train and {len(val_idx):,} "
        f"source-validation rows; target sample has {len(target_y):,} rows.",
        log_path,
    )

    for dataset_name, role, X, y in (
        (source_dataset, "source", source_X, source_y),
        (target_dataset, "target", target_X, target_y),
    ):
        _save_dataset_inventory(
            dataset_name,
            role,
            X,
            y,
            X.attrs.get("source_member_counts", {}),
            dataset_config["datasets"][dataset_name],
            archive_records[dataset_name],
            output_dir,
        )

    base_rf = (
        baseline_rf_parameters(required=True)
        if experiment == "E1"
        else dict(model_config["baselines"]["random_forest"])
    )
    trained = []
    validation_rows = []
    for candidate in CLASS_WEIGHT_CANDIDATES:
        _log(f"Training {experiment}/{candidate} Random Forest.", log_path)
        reset_audit()
        set_seed(seed)
        parameters = _candidate_parameters(base_rf, candidate, seed)
        candidate_model_config = copy.deepcopy(model_config)
        candidate_model_config.setdefault("baselines", {}).setdefault(
            "random_forest", {}
        ).update(parameters)
        tag = f"phase3_{experiment}_{candidate}_seed{seed}"
        started = time.perf_counter()
        bundle = prepare_source_system(
            source_dataset,
            source_X,
            np.asarray(source_y, dtype=np.int64),
            None,
            seed=seed,
            exp_cfg=run_cfg,
            model_cfg=candidate_model_config,
            run_baselines=False,
            tune=False,
            save_models=False,
            processed_root=str(output_dir / "processed"),
            rf_params_override=parameters,
            artifact_tag=tag,
        )
        elapsed = time.perf_counter() - started
        _log(
            f"Fitted {experiment}/{candidate} in {elapsed:.1f}s; "
            "calculating source-validation metrics.",
            log_path,
        )
        system = bundle["system"]
        val_probabilities = system.cal.predict(
            system.clf.predict_proba(bundle["s_val"].X)[:, 1]
        )
        val_metrics, val_classes = _metric_row(
            bundle["s_val"].y,
            val_probabilities,
            float(system.cfg.threshold),
        )
        val_metrics.update(
            {
                "experiment": experiment,
                "source": source_dataset,
                "target": target_dataset,
                "class_weight_candidate": candidate,
                "seed": int(seed),
                "source_train_rows": int(len(bundle["s_train"].y)),
                "source_validation_rows": int(len(bundle["s_val"].y)),
                "training_time_seconds": float(elapsed),
                "validation_fpr_cap": float(run_cfg.get("source_fpr_cap", 0.05)),
                "selected_by_source_validation": False,
            }
        )
        validation_rows.append(val_metrics)
        class_frame = pd.DataFrame(val_classes.tolist())
        class_frame.insert(0, "class_weight_candidate", candidate)
        class_frame.insert(0, "experiment", experiment)
        class_frame.insert(0, "cohort", "source_validation")
        _write_csv(
            class_frame,
            output_dir
            / "metrics"
            / f"{experiment}_{candidate}_source_validation_per_class.csv",
        )
        threshold_table = analyze_thresholds(bundle["s_val"].y, val_probabilities)
        threshold_table.insert(0, "class_weight_candidate", candidate)
        threshold_table.insert(0, "experiment", experiment)
        _write_csv(
            threshold_table,
            output_dir / "metrics" / f"{experiment}_{candidate}_thresholds.csv",
        )
        validation_prediction_frame = pd.DataFrame(
            {
                "sample_id": source_X.attrs["source_sample_ids"][val_idx],
                "actual_label": np.asarray(bundle["s_val"].y, dtype=np.int64),
                "attack_probability": val_probabilities,
                "predicted_label": (
                    val_probabilities >= float(system.cfg.threshold)
                ).astype(np.int64),
            }
        )
        _write_csv(
            validation_prediction_frame,
            output_dir
            / "predictions"
            / f"{experiment}_{candidate}_source_validation.csv",
        )
        model_path = (
            output_dir
            / "trained_models"
            / f"{experiment}_{candidate}_seed{seed}.joblib"
        )
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(system, model_path, compress=3)
        config = {
            "status": "trained_waiting_for_final_evaluation",
            "phase": "Phase 3 initial class-weight comparison",
            "experiment": experiment,
            "source": source_dataset,
            "target": target_dataset,
            "class_weight_candidate": candidate,
            "model_parameters": parameters,
            "seed": int(seed),
            "source_train_rows": int(len(bundle["s_train"].y)),
            "source_validation_rows": int(len(bundle["s_val"].y)),
            "target_rows": int(len(target_y)),
            "source_feature_columns": model_features,
            "base_common_features": features,
            "feature_set": "legacy; six model columns derived from three common inputs",
            "threshold": float(system.cfg.threshold),
            "threshold_objective": run_cfg.get("threshold_objective", "macro_f1"),
            "source_fpr_cap": run_cfg.get("source_fpr_cap", 0.05),
            "validation_metrics": val_metrics,
            "training_time_seconds": float(elapsed),
            "archive_checksums": {
                source_dataset: archive_records[source_dataset],
                target_dataset: archive_records[target_dataset],
            },
            "preprocessing_fit_scope": "source_train only",
            "target_labels_used_for_selection": False,
            "archive_extracted_or_modified": False,
            "model_path": str(model_path.resolve()),
            "git_commit": git_commit_hash(),
        }
        _write_json(
            config,
            output_dir
            / "training_configs"
            / f"{experiment}_{candidate}_seed{seed}.json",
        )
        trained.append(
            {
                "candidate": candidate,
                "system": system,
                "validation_metrics": val_metrics,
                "model_path": model_path,
                "training_time_seconds": elapsed,
            }
        )

    selected_candidate = _select_validation_candidate(
        validation_rows, float(run_cfg.get("source_fpr_cap", 0.05))
    )
    for row in validation_rows:
        row["selected_by_source_validation"] = (
            row["class_weight_candidate"] == selected_candidate
        )
    validation_path = output_dir / "metrics" / f"{experiment}_source_validation.csv"
    _write_csv(pd.DataFrame(validation_rows), validation_path)
    _write_json(
        {
            "experiment": experiment,
            "selected_candidate": selected_candidate,
            "selection_scope": "source_validation_only",
            "objective": "highest Macro-F1 under source validation FPR <= configured cap",
            "tie_breakers": ["higher attack recall", "lower FPR", "candidate name"],
            "fpr_cap": float(run_cfg.get("source_fpr_cap", 0.05)),
            "validation_candidates": validation_rows,
        },
        output_dir / "metrics" / f"{experiment}_source_selection.json",
    )
    _log(
        f"Selected {experiment}/{selected_candidate} from source validation only; "
        "beginning one-time candidate target evaluation.",
        log_path,
    )

    target_split = DataSplit(
        name=f"phase3_{experiment}_target_test",
        role="target_test",
        X=None,
        y=np.asarray(target_y, dtype=np.int64),
        raw=target_X,
    )
    target_results = []
    for item in trained:
        _log(
            f"Evaluating held-out target for {experiment}/{item['candidate']}.",
            log_path,
        )
        system = item["system"]
        reset_audit()
        audit("final_evaluation", target_split)
        started = time.perf_counter()
        decision = system.decide(target_X)
        inference_seconds = time.perf_counter() - started
        target_metrics, target_classes = _metric_row(
            target_y,
            decision["p"],
            float(system.cfg.threshold),
        )
        target_metrics.update(
            {
                "experiment": experiment,
                "source": source_dataset,
                "target": target_dataset,
                "class_weight_candidate": item["candidate"],
                "seed": int(seed),
                "source_validation_selected": (
                    item["candidate"] == selected_candidate
                ),
                "training_time_seconds": float(item["training_time_seconds"]),
                "inference_time_seconds": float(inference_seconds),
                "inference_ms_per_sample": (
                    inference_seconds * 1000 / max(len(target_y), 1)
                ),
                "model_size_bytes": int(item["model_path"].stat().st_size),
            }
        )
        target_results.append(target_metrics)
        class_frame = pd.DataFrame(target_classes.tolist())
        class_frame.insert(0, "class_weight_candidate", item["candidate"])
        class_frame.insert(0, "experiment", experiment)
        class_frame.insert(0, "cohort", "target_test")
        _write_csv(
            class_frame,
            output_dir
            / "metrics"
            / f"{experiment}_{item['candidate']}_target_per_class.csv",
        )
        sample_ids = target_X.attrs["source_sample_ids"]
        categories = (
            target_categories.astype(str).to_numpy()
            if target_categories is not None
            else np.repeat("", len(target_y))
        )
        prediction_frame = pd.DataFrame(
            {
                "sample_id": sample_ids,
                "archive_member": target_X.attrs["source_member_names"],
                "source_row_number": target_X.attrs["source_row_numbers"],
                "actual_label": np.asarray(target_y, dtype=np.int64),
                "predicted_label": (decision["p"] >= system.cfg.threshold).astype(int),
                "attack_probability": decision["p"],
                "attack_category": categories,
            }
        )
        _write_csv(
            prediction_frame,
            output_dir
            / "predictions"
            / f"{experiment}_{item['candidate']}_target_test.csv",
        )
        matrix = confusion_matrix(target_y, prediction_frame["predicted_label"], labels=[0, 1])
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
            output_dir
            / "confusion_matrices"
            / f"{experiment}_{item['candidate']}_target.csv",
        )
        audit_path = (
            output_dir
            / "leakage_audits"
            / f"{experiment}_{item['candidate']}_seed{seed}.json"
        )
        if not leakage_report(audit_path):
            raise RuntimeError(
                f"Target leakage audit failed for {experiment}/{item['candidate']}."
            )
        target_metrics["leakage_audit_path"] = str(audit_path.resolve())
        _log(
            f"Finished target evaluation for {experiment}/{item['candidate']}: "
            f"Macro-F1={target_metrics['macro_f1']:.4f}, "
            f"attack recall={target_metrics['attack_recall']:.4f}, "
            f"FPR={target_metrics['fpr']:.4f}.",
            log_path,
        )
    return {
        "experiment": experiment,
        "source": source_dataset,
        "target": target_dataset,
        "selected_candidate": selected_candidate,
        "validation_results": validation_rows,
        "target_results": target_results,
    }


def _compare_to_phase2(
    experiment: str, target_results: list[dict], output_dir: Path
) -> pd.DataFrame:
    baseline_path = ROOT / "results" / "phase2" / "baseline_results.csv"
    if not baseline_path.is_file():
        raise FileNotFoundError(f"Frozen Phase 2 baseline results are missing: {baseline_path}")
    baseline = pd.read_csv(baseline_path)
    run_id = BASELINE_REFERENCE_IDS[experiment]
    baseline_rows = baseline.loc[
        (baseline["experiment"].astype(str) == experiment)
        & (baseline["run_id"].astype(str) == run_id)
        & (baseline["status"].astype(str) == "completed")
    ]
    if len(baseline_rows) != 1:
        raise RuntimeError(
            f"Expected exactly one frozen Phase 2 reference for {experiment}/{run_id}; "
            f"found {len(baseline_rows)}."
        )
    reference = baseline_rows.iloc[0]
    rows = []
    for result in target_results:
        rows.append(
            {
                "experiment": experiment,
                "class_weight_candidate": result["class_weight_candidate"],
                "phase2_reference_run_id": run_id,
                "baseline_accuracy": float(reference["accuracy"]),
                "candidate_accuracy": result["accuracy"],
                "delta_accuracy": result["accuracy"] - float(reference["accuracy"]),
                "baseline_macro_f1": float(reference["macro_f1"]),
                "candidate_macro_f1": result["macro_f1"],
                "delta_macro_f1": result["macro_f1"] - float(reference["macro_f1"]),
                "baseline_attack_recall": float(reference["attack_recall"]),
                "candidate_attack_recall": result["attack_recall"],
                "delta_attack_recall": (
                    result["attack_recall"] - float(reference["attack_recall"])
                ),
                "baseline_fpr": float(reference["fpr"]),
                "candidate_fpr": result["fpr"],
                "delta_fpr": result["fpr"] - float(reference["fpr"]),
                "target_performance_used_for_model_selection": False,
            }
        )
    frame = pd.DataFrame(rows)
    _write_csv(frame, output_dir / "metrics" / f"{experiment}_phase2_comparison.csv")
    return frame


def _write_report(config: dict, output_dir: Path) -> Path:
    lines = [
        "# Phase 3 Initial Training Results",
        "",
        "## Scope",
        "",
        "This run trains unweighted, balanced, and balanced-subsample Random Forest "
        "candidates for the Phase 2 E1/E2 directions. The Phase 2 artifacts are unchanged. "
        "Preprocessing, calibration, and threshold selection use source training/validation "
        "only; target labels are used only for the final candidate evaluation.",
        "",
        "Only CIC-IDS2017 and UNSW-NB15 were used. Archives were read without extraction "
        "or modification. CIC passed the recorded CRC check. The existing UNSW archive "
        "manifest records a successful stream listing and SHA-256, not a full CRC pass. "
        "ToN-IoT was not used because its existing integrity manifest records truncated input.",
        "",
        "The verified feature mapping has three common primitive inputs "
        "(flow duration, forward packets, backward packets); the legacy model representation "
        "derives six model columns from them. The attached earlier class-weight comparison "
        "used the separate extended-feature E1 experiment and is not directly comparable.",
        "",
        "## Source-validation candidate results",
        "",
        "| Experiment | Candidate | Threshold | Macro-F1 | Attack recall | FPR | Selected |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for outcome in config["experiments"]:
        for row in outcome["validation_results"]:
            lines.append(
                f"| {row['experiment']} | {row['class_weight_candidate']} | "
                f"{row['threshold']:.2f} | {row['macro_f1']:.4f} | "
                f"{row['attack_recall']:.4f} | {row['fpr']:.4f} | "
                f"{'yes' if row['selected_by_source_validation'] else 'no'} |"
            )
    lines.extend(
        [
            "",
            "## Frozen target-test results",
            "",
            "| Experiment | Candidate | Accuracy | Macro-F1 | Attack recall | FPR | FNR | ROC-AUC | PR-AUC |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for outcome in config["experiments"]:
        for row in outcome["target_results"]:
            lines.append(
                f"| {row['experiment']} | {row['class_weight_candidate']} | "
                f"{row['accuracy']:.4f} | {row['macro_f1']:.4f} | "
                f"{row['attack_recall']:.4f} | {row['fpr']:.4f} | "
                f"{row['fnr']:.4f} | {row['roc_auc']:.4f} | {row['pr_auc']:.4f} |"
            )
    lines.extend(
        [
            "",
            "Target outcomes are reported for evaluation only and did not select the model "
            "or threshold. Compare them with `metrics/*_phase2_comparison.csv`; no target "
            "metric alone is evidence of a reliable improvement.",
            "",
            "## Reproducibility",
            "",
            f"- Seed: {config['seed']}.",
            f"- Command: `{config['command']}`.",
            "- The run configuration, model artifacts, source split manifests, target sample "
            "manifests, predictions, confusion matrices, and leakage audits are saved beside "
            "this report.",
            "- Results are single-seed initial candidates. Multi-seed stability, resampling, "
            "hyperparameter search, calibration comparisons, feature ablations, and ToN-IoT "
            "training have not been performed.",
            "",
        ]
    )
    report_text = "\n".join(lines)
    run_report = output_dir / "reports" / "phase3_training_report.md"
    run_report.parent.mkdir(parents=True, exist_ok=True)
    run_report.write_text(report_text, encoding="utf-8")
    docs_dir = ROOT / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    docs_report = docs_dir / "phase3_training_report.md"
    if docs_report.exists():
        docs_report = docs_dir / (
            f"phase3_training_report_{output_dir.name}.md"
        )
    docs_report.write_text(report_text, encoding="utf-8")
    return docs_report


def run(
    experiments: list[str],
    seed: int,
    output_dir: Path,
) -> dict:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite non-empty Phase 3 output directory: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    for directory in (
        "dataset_inventory",
        "feature_engineering",
        "split_manifests",
        "trained_models",
        "training_configs",
        "predictions",
        "confusion_matrices",
        "metrics",
        "leakage_audits",
        "training_logs",
        "processed",
    ):
        (output_dir / directory).mkdir(parents=True, exist_ok=True)
    started_utc = datetime.now(timezone.utc).isoformat()
    dataset_config = load_yaml(ROOT / "configs" / "dataset_config.yaml")
    experiment_config = load_yaml(ROOT / "configs" / "experiment_config.yaml")
    model_config = load_yaml(ROOT / "configs" / "model_config.yaml")
    mapping = load_mapping(str(ROOT / "configs" / "feature_mapping.yaml"))
    manifest = load_json(ROOT / "results" / "reports" / "dataset_manifest.json")
    archive_records = _archive_preflight(dataset_config, manifest, output_dir)
    feature_rows = []
    for feature in resolve_common_features(mapping, ["cic", "unsw"]):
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
                "compatibility": (
                    "verified/transformable for this pair"
                    if all(
                        spec["status"][dataset] in {"equivalent", "transformable"}
                        for dataset in ("cic", "unsw")
                    )
                    else "excluded"
                ),
                "notes": spec.get("notes", ""),
            }
        )
    _write_csv(
        pd.DataFrame(feature_rows),
        output_dir / "feature_engineering" / "feature_mapping_report.csv",
    )

    outcomes = []
    for experiment in experiments:
        if experiment not in PHASE3_EXPERIMENTS:
            raise ValueError(f"Unsupported Phase 3 initial experiment: {experiment}")
        log_path = output_dir / "training_logs" / f"{experiment}_seed{seed}.log"
        log_path.write_text(
            f"Started: {datetime.now(timezone.utc).isoformat()}\n"
            f"Experiment: {experiment}\nSeed: {seed}\n"
            f"Candidates: {', '.join(CLASS_WEIGHT_CANDIDATES)}\n"
            "Target labels are reserved for post-training final evaluation.\n",
            encoding="utf-8",
        )
        try:
            outcome = _prepare_direction(
                experiment,
                seed,
                output_dir,
                dataset_config,
                experiment_config,
                model_config,
                mapping,
                archive_records,
                log_path,
            )
            comparisons = _compare_to_phase2(
                experiment, outcome["target_results"], output_dir
            )
            outcome["phase2_comparison"] = comparisons.to_dict(orient="records")
            outcomes.append(outcome)
            log_path.write_text(
                log_path.read_text(encoding="utf-8")
                + f"Completed: {datetime.now(timezone.utc).isoformat()}\n"
                + f"Source-validation selected candidate: {outcome['selected_candidate']}\n"
                + "Target evaluation completed after candidate training and selection.\n",
                encoding="utf-8",
            )
        except Exception:
            log_path.write_text(
                log_path.read_text(encoding="utf-8")
                + f"FAILED: {traceback.format_exc()}\n",
                encoding="utf-8",
            )
            raise

    validation_rows = [
        row for outcome in outcomes for row in outcome["validation_results"]
    ]
    target_rows = [row for outcome in outcomes for row in outcome["target_results"]]
    _write_csv(
        pd.DataFrame(validation_rows),
        output_dir / "metrics" / "source_validation_summary.csv",
    )
    _write_csv(
        pd.DataFrame(target_rows),
        output_dir / "metrics" / "target_test_summary.csv",
    )
    config = {
        "status": "completed",
        "phase": "Phase 3 initial class-weight comparison",
        "started_utc": started_utc,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "experiments": outcomes,
        "seed": int(seed),
        "class_weight_candidates": CLASS_WEIGHT_VALUES,
        "model_selection": {
            "scope": "source_validation_only",
            "objective": "maximize Macro-F1 subject to source validation FPR <= 0.05",
            "target_test_labels_used_for_selection": False,
        },
        "feature_set": "legacy; six model columns derived from three common inputs",
        "datasets": ["CIC-IDS2017", "UNSW-NB15"],
        "ToN-IoT": {
            "status": "not_used",
            "reason": "Existing integrity manifest records truncated input.",
        },
        "archive_extracted_or_modified": False,
        "archive_records": archive_records,
        "git_commit": git_commit_hash(),
        "package_versions": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "pandas", "scikit-learn", "joblib")
        },
    }
    config["report_path"] = str(_write_report(config, output_dir).resolve())
    _write_json(config, output_dir / "run_config.json")
    return config


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train three source-only class-weight variants for CIC/UNSW Phase 3 "
            "without changing frozen Phase 2 outputs."
        )
    )
    parser.add_argument("--experiments", nargs="+", choices=("E1", "E2"), default=["E1", "E2"])
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--output-dir",
        default="",
        help="Unique output directory; defaults to a timestamped Phase 3 run directory.",
    )
    args = parser.parse_args()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else ROOT / "results" / "phase3" / "initial_training" / timestamp
    )
    result = run(args.experiments, args.seed, output_dir)
    print(
        f"Completed Phase 3 initial training for {', '.join(args.experiments)} "
        f"(seed={args.seed}). Outputs: {output_dir}"
    )
    for experiment in result["experiments"]:
        print(
            f"{experiment['experiment']} source-validation selection: "
            f"{experiment['selected_candidate']}"
        )


if __name__ == "__main__":
    main()

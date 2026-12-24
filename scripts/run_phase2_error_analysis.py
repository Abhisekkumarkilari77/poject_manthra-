"""Analyze saved Phase 2 predictions without retraining or changing thresholds."""

import argparse
import ast
import fnmatch
import hashlib
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.feature_mapping import (  # noqa: E402
    harmonise,
    harmonised_feature_columns,
    load_mapping,
    make_labels,
    required_raw_columns,
)
from src.data.ingestion import load_dataset  # noqa: E402
from src.data.preprocessing import source_splits  # noqa: E402
from src.utils.io import load_json, load_yaml  # noqa: E402


EXPECTED_DIRECTIONS = {
    "E1": ("cic", "unsw", "E1"),
    "E2": ("unsw", "cic", "E3"),
}
CLASS_NAMES = {0: "Benign", 1: "Attack"}
FEATURE_ID_COLUMNS = {"cic": ["Flow ID"], "unsw": ["id"]}


def _project_path(path_value: str | Path, root: Path = ROOT) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else root / path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    raise TypeError(f"Cannot serialize {type(value).__name__} to JSON.")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, default=_json_default, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8")


def _log(log_path: Path, message: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"{datetime.now(timezone.utc).isoformat()} {message}\n")


def _run_key(row: dict) -> tuple[str, str, int]:
    return str(row["experiment"]), str(row["run_id"]), int(row["seed"])


def _config_path(row: dict, phase2_root: Path) -> Path:
    name = f"{row['experiment']}_seed{int(row['seed'])}_{row['run_id']}.json"
    return phase2_root / "experiment_configs" / name


def _load_completed_rows(results_path: Path) -> tuple[pd.DataFrame, list[dict]]:
    if not results_path.is_file():
        raise FileNotFoundError(f"Baseline result index not found: {results_path}")
    frame = pd.read_csv(results_path)
    required = {
        "status",
        "experiment",
        "repository_experiment",
        "run_id",
        "seed",
        "source",
        "target",
        "target_rows",
        "threshold",
        "prediction_path",
        "confusion_matrix_path",
        "model_path",
        "leakage_audit_path",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Baseline result index is missing columns: {missing}")
    rows = frame.loc[frame["status"] == "completed"].to_dict(orient="records")
    if not rows:
        raise ValueError("No completed baseline runs are recorded.")
    return frame, rows


def _select_reference_runs(rows: list[dict], phase2_root: Path) -> dict[str, dict]:
    selected = {}
    for experiment, (source, target, repository_experiment) in EXPECTED_DIRECTIONS.items():
        candidates = [
            row
            for row in rows
            if str(row["experiment"]) == experiment
            and str(row["source"]) == source
            and str(row["target"]) == target
            and str(row["repository_experiment"]) == repository_experiment
        ]
        if experiment == "E1":
            candidates = [
                row
                for row in candidates
                if _config_path(row, phase2_root).is_file()
                and load_json(_config_path(row, phase2_root)).get(
                    "model_parameter_source"
                )
                == "experiments/E1_baseline_v2/run_details.json"
            ]
        if not candidates:
            raise RuntimeError(
                f"No reference Phase 2 {experiment} run matches "
                f"{source}->{target} ({repository_experiment})."
            )
        candidates.sort(
            key=lambda row: (
                str(
                    load_json(_config_path(row, phase2_root)).get(
                        "completed_utc", ""
                    )
                )
                if _config_path(row, phase2_root).is_file()
                else "",
                str(row["run_id"]),
            )
        )
        selected[experiment] = candidates[-1]
    return selected


def _read_confusion(path: Path) -> np.ndarray:
    matrix = pd.read_csv(path, index_col=0)
    if matrix.shape != (2, 2):
        raise ValueError(f"Expected a 2x2 confusion matrix in {path}, got {matrix.shape}.")
    values = matrix.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"Confusion matrix contains invalid values: {path}")
    return values.astype(np.int64)


def _prediction_metrics(actual: np.ndarray, predicted: np.ndarray, probabilities: np.ndarray) -> dict:
    actual = np.asarray(actual, dtype=np.int64)
    predicted = np.asarray(predicted, dtype=np.int64)
    tn = int(((actual == 0) & (predicted == 0)).sum())
    fp = int(((actual == 0) & (predicted == 1)).sum())
    fn = int(((actual == 1) & (predicted == 0)).sum())
    tp = int(((actual == 1) & (predicted == 1)).sum())
    total = max(len(actual), 1)
    benign_predicted = tn + fn
    benign_actual = tn + fp
    attack_actual = fn + tp
    attack_predicted = fp + tp
    return {
        "rows": int(len(actual)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": (tn + tp) / total,
        "attack_precision": tp / max(attack_predicted, 1),
        "attack_recall": tp / max(attack_actual, 1),
        "attack_f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "benign_precision": tn / max(benign_predicted, 1),
        "benign_recall": tn / max(benign_actual, 1),
        "macro_f1": (
            (2 * tn / max(2 * tn + fp + fn, 1))
            + (2 * tp / max(2 * tp + fp + fn, 1))
        )
        / 2,
        "weighted_f1": (
            (2 * tn / max(2 * tn + fp + fn, 1)) * benign_actual
            + (2 * tp / max(2 * tp + fp + fn, 1)) * attack_actual
        )
        / total,
        "fpr": fp / max(benign_actual, 1),
        "fnr": fn / max(attack_actual, 1),
        "false_discovery_rate": fp / max(attack_predicted, 1),
        "false_positives_per_1000_benign": 1000 * fp / max(benign_actual, 1),
        "tn_pct_total": 100 * tn / total,
        "fp_pct_total": 100 * fp / total,
        "fn_pct_total": 100 * fn / total,
        "tp_pct_total": 100 * tp / total,
        "mean_attack_probability": float(np.mean(probabilities)),
    }


def _audit_rows(
    rows: list[dict],
    selected: dict[str, dict],
    phase2_root: Path,
    root: Path,
) -> list[dict]:
    selected_keys = {_run_key(row) for row in selected.values()}
    audit_rows = []
    for row in rows:
        key = _run_key(row)
        config_path = _config_path(row, phase2_root)
        files = {
            "configuration": config_path,
            "prediction": _project_path(row["prediction_path"], root),
            "confusion_matrix": _project_path(row["confusion_matrix_path"], root),
            "model": _project_path(row["model_path"], root),
            "leakage_audit": _project_path(row["leakage_audit_path"], root),
        }
        selected_for_analysis = key in selected_keys
        checks = {f"{name}_exists": path.is_file() for name, path in files.items()}
        row_audit = {
            "experiment": row["experiment"],
            "repository_experiment": row["repository_experiment"],
            "run_id": row["run_id"],
            "seed": int(row["seed"]),
            "source": row["source"],
            "target": row["target"],
            "selected_for_analysis": selected_for_analysis,
            "selection_note": (
                "Reference run selected from its recorded model parameter source."
                if selected_for_analysis
                else "Historical/non-reference row retained in audit; not used for analysis."
            ),
            **checks,
            "prediction_rows": None,
            "prediction_row_count_matches": False,
            "labels_present": False,
            "labels_valid": False,
            "predictions_valid": False,
            "probabilities_valid": False,
            "prediction_matches_threshold": False,
            "confusion_matches_saved_matrix": False,
            "confusion_matches_result_row": False,
            "result_metrics_match_saved_predictions": False,
            "saved_per_class_metrics_match": False,
            "saved_attack_category_recall_match": False,
            "run_configuration_matches": False,
            "leakage_audit_passed": False,
            "duplicate_prediction_id_count": None,
            "persisted_sample_id_available": False,
            "status": "incomplete",
            "issues": [],
        }
        for check_name in (
            "configuration",
            "prediction",
            "confusion_matrix",
            "model",
            "leakage_audit",
        ):
            if not checks[f"{check_name}_exists"]:
                row_audit["issues"].append(f"missing:{check_name}")

        config = None
        if config_path.is_file():
            config = load_json(config_path)
            row_audit["run_configuration_matches"] = all(
                str(config.get(config_key)) == str(expected)
                for config_key, expected in (
                    ("experiment", row["experiment"]),
                    ("run_id", row["run_id"]),
                    ("source", row["source"]),
                    ("target", row["target"]),
                )
            ) and int(config.get("seed", -1)) == int(row["seed"])
        if files["leakage_audit"].is_file():
            leakage = load_json(files["leakage_audit"])
            row_audit["leakage_audit_passed"] = (
                bool(leakage.get("passed")) and not leakage.get("violations")
            )

        prediction_path = files["prediction"]
        if prediction_path.is_file():
            predictions = pd.read_csv(prediction_path, keep_default_na=False)
            row_audit["prediction_rows"] = int(len(predictions))
            row_audit["prediction_row_count_matches"] = (
                len(predictions) == int(row["target_rows"])
            )
            row_audit["persisted_sample_id_available"] = any(
                column in predictions.columns
                for column in ("sample_id", "row_id", "flow_id", "id")
            )
            required_columns = {
                "actual_label",
                "predicted_label",
                "attack_probability",
                "attack_category",
            }
            missing_columns = sorted(required_columns - set(predictions.columns))
            if missing_columns:
                row_audit["issues"].append(
                    f"prediction_missing_columns:{','.join(missing_columns)}"
                )
            else:
                actual = pd.to_numeric(predictions["actual_label"], errors="coerce")
                predicted = pd.to_numeric(
                    predictions["predicted_label"], errors="coerce"
                )
                probability = pd.to_numeric(
                    predictions["attack_probability"], errors="coerce"
                )
                row_audit["labels_present"] = bool(
                    actual.notna().all() and predictions["attack_category"].ne("").all()
                )
                row_audit["labels_valid"] = bool(actual.isin([0, 1]).all())
                row_audit["predictions_valid"] = bool(predicted.isin([0, 1]).all())
                row_audit["probabilities_valid"] = bool(
                    probability.notna().all()
                    and np.isfinite(probability.to_numpy(dtype=float)).all()
                    and probability.between(0, 1).all()
                )
                if config and row_audit["probabilities_valid"]:
                    row_audit["prediction_matches_threshold"] = bool(
                        np.array_equal(
                            predicted.to_numpy(dtype=int),
                            (
                                probability.to_numpy(dtype=float)
                                >= float(config["resolved_source_threshold"])
                            ).astype(int),
                        )
                    )
                row_audit["duplicate_prediction_id_count"] = (
                    int(predictions["sample_id"].duplicated().sum())
                    if "sample_id" in predictions.columns
                    else None
                )
                if (
                    row_audit["prediction_row_count_matches"]
                    and row_audit["labels_valid"]
                    and row_audit["predictions_valid"]
                ):
                    metrics = _prediction_metrics(
                        actual.to_numpy(dtype=int),
                        predicted.to_numpy(dtype=int),
                        probability.to_numpy(dtype=float),
                    )
                    if files["confusion_matrix"].is_file():
                        matrix = _read_confusion(files["confusion_matrix"])
                        row_audit["confusion_matches_saved_matrix"] = bool(
                            np.array_equal(
                                matrix,
                                np.array(
                                    [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]]
                                ),
                            )
                        )
                    row_audit["confusion_matches_result_row"] = all(
                        int(row[field]) == metrics[metric]
                        for field, metric in (
                            ("true_negative", "tn"),
                            ("false_positive", "fp"),
                            ("false_negative", "fn"),
                            ("true_positive", "tp"),
                        )
                    )
                    metric_fields = (
                        ("accuracy", "accuracy"),
                        ("macro_f1", "macro_f1"),
                        ("weighted_f1", "weighted_f1"),
                        ("attack_recall", "attack_recall"),
                        ("attack_precision", "attack_precision"),
                        ("fpr", "fpr"),
                        ("fnr", "fnr"),
                    )
                    row_audit["result_metrics_match_saved_predictions"] = all(
                        np.isclose(
                            float(row[field]),
                            float(metrics[metric]),
                            rtol=0,
                            atol=1e-12,
                        )
                        for field, metric in metric_fields
                    )

        for check in (
            "run_configuration_matches",
            "leakage_audit_passed",
        ):
            if not row_audit[check]:
                row_audit["issues"].append(f"failed:{check}")

        if selected_for_analysis:
            for check in (
                "configuration_exists",
                "prediction_exists",
                "confusion_matrix_exists",
                "model_exists",
                "leakage_audit_exists",
                "prediction_row_count_matches",
                "labels_present",
                "labels_valid",
                "predictions_valid",
                "probabilities_valid",
                "prediction_matches_threshold",
                "confusion_matches_saved_matrix",
                "confusion_matches_result_row",
                "result_metrics_match_saved_predictions",
            ):
                if not row_audit[check]:
                    row_audit["issues"].append(f"failed:{check}")
            row_audit["status"] = (
                "ready_for_reconstruction" if not row_audit["issues"] else "failed"
            )
        elif row_audit["issues"]:
            row_audit["status"] = "excluded_incomplete_historical_run"
        else:
            row_audit["status"] = "excluded_historical_run_valid"
        audit_rows.append(row_audit)
    return audit_rows


def _verify_saved_metric_tables(
    run: dict, per_class_path: Path, category_path: Path
) -> tuple[bool, bool]:
    experiment = run["experiment"]
    run_id = str(run["row"]["run_id"])
    per_class = pd.read_csv(per_class_path, keep_default_na=False)
    class_rows = per_class.loc[
        (per_class["experiment"].astype(str) == experiment)
        & (per_class["run_id"].astype(str) == run_id)
    ]
    expected_classes = {
        "Benign": (
            run["metrics"]["benign_precision"],
            run["metrics"]["benign_recall"],
            2
            * run["metrics"]["tn"]
            / max(
                2 * run["metrics"]["tn"] + run["metrics"]["fp"] + run["metrics"]["fn"],
                1,
            ),
            run["metrics"]["tn"] + run["metrics"]["fp"],
        ),
        "Attack": (
            run["metrics"]["attack_precision"],
            run["metrics"]["attack_recall"],
            run["metrics"]["attack_f1"],
            run["metrics"]["fn"] + run["metrics"]["tp"],
        ),
    }
    per_class_matches = len(class_rows) == 2
    if per_class_matches:
        for _, record in class_rows.iterrows():
            label = str(record["class_label"])
            if label not in expected_classes:
                per_class_matches = False
                break
            expected = expected_classes[label]
            actual_values = [
                float(record["precision"]),
                float(record["recall"]),
                float(record["f1"]),
                int(record["support"]),
            ]
            if not (
                np.allclose(actual_values[:3], expected[:3], rtol=0, atol=1e-12)
                and actual_values[3] == expected[3]
            ):
                per_class_matches = False
                break

    saved_categories = pd.read_csv(category_path, keep_default_na=False)
    saved_categories = saved_categories.loc[
        (saved_categories["experiment"].astype(str) == experiment)
        & (saved_categories["run_id"].astype(str) == run_id)
    ]
    expected_category_rows = _category_rows(run, run["source"])
    category_matches = len(saved_categories) == len(expected_category_rows)
    if category_matches:
        saved_by_name = {
            str(record["attack_category"]): record
            for record in saved_categories.to_dict(orient="records")
        }
        for expected in expected_category_rows:
            record = saved_by_name.get(expected["attack_category"])
            metric_pairs = (
                ("support", "total"),
                ("detected", "detected"),
                ("missed", "missed"),
            )
            if record is None or any(
                int(record[saved_column]) != int(expected[expected_column])
                for saved_column, expected_column in metric_pairs
            ) or not np.isclose(
                float(record["attack_recall"]),
                float(expected["attack_recall"]),
                rtol=0,
                atol=1e-12,
            ):
                category_matches = False
                break
    return bool(per_class_matches), bool(category_matches)


def _load_role(
    role_key: str,
    canonical_dataset: str,
    run_config: dict,
    dataset_config: dict,
    mapping: dict,
    base_features: list[str],
    role_cache: dict,
    root: Path,
) -> dict:
    dataset_info = dataset_config["datasets"][canonical_dataset]
    if role_key == "unsw_train":
        members = dataset_info["source_archive_members"]
    elif role_key == "unsw_test":
        members = dataset_info["target_archive_members"]
    else:
        members = dataset_info["archive_members"]

    usecols = required_raw_columns(mapping, canonical_dataset, base_features)
    category_column = dataset_info.get("attack_cat_col")
    if category_column and category_column not in usecols:
        usecols.append(category_column)
    for identifier_column in FEATURE_ID_COLUMNS.get(canonical_dataset, []):
        if identifier_column not in usecols:
            usecols.append(identifier_column)

    source_path = _project_path(dataset_info["dir"], root)
    if not source_path.is_file():
        raise FileNotFoundError(f"Configured dataset archive is missing: {source_path}")
    max_rows = int(run_config["sampling"]["max_rows_per_dataset"])
    if canonical_dataset == "unsw":
        all_members = list(
            dict.fromkeys(
                dataset_info["source_archive_members"]
                + dataset_info["target_archive_members"]
            )
        )
        archive_cache_key = (
            "unsw_all_members",
            tuple(all_members),
            int(run_config["seed"]),
            tuple(usecols),
        )
        if archive_cache_key not in role_cache:
            all_rows = load_dataset(
                source_path,
                usecols=usecols,
                max_rows=None,
                seed=int(run_config["seed"]),
                members=all_members,
                include_source_row=True,
            )
            role_cache[archive_cache_key] = all_rows
        all_rows = role_cache[archive_cache_key]
        member_mask = all_rows["__source_member"].map(
            lambda member: any(
                fnmatch.fnmatchcase(member, pattern) for pattern in members
            )
        )
        raw = all_rows.loc[member_mask].copy().reset_index(drop=True)
        if len(raw) > max_rows:
            raise RuntimeError(
                f"{role_key} contains {len(raw)} rows, above baseline sampling cap "
                f"{max_rows}; exact deterministic reconstruction requires the original sampler."
            )
        member_counts = {
            str(name): int(count)
            for name, count in raw["__source_member"].value_counts().items()
        }
        raw.attrs["ingestion"] = {
            **all_rows.attrs.get("ingestion", {}),
            "sampled_rows_by_member": member_counts,
        }
    else:
        raw = load_dataset(
            source_path,
            usecols=usecols,
            max_rows=max_rows,
            seed=int(run_config["seed"]),
            members=members,
            include_source_row=True,
        )
    if "__source_row_number" not in raw or "__source_member" not in raw:
        raise RuntimeError(f"Source-row provenance was not returned for {role_key}.")

    model_features = run_config["feature_mapping"]["model_features"]
    features = harmonise(
        raw,
        canonical_dataset,
        mapping,
        base_features,
        feature_set=run_config["feature_mapping"]["feature_set"],
    ).loc[:, model_features]
    labels = make_labels(raw, canonical_dataset, mapping)
    if category_column and category_column in raw:
        categories = raw[category_column].astype(str).reset_index(drop=True)
    else:
        categories = pd.Series(["<missing>"] * len(raw), dtype=str)
    identifier_column = next(
        (
            name
            for name in FEATURE_ID_COLUMNS.get(canonical_dataset, [])
            if name in raw.columns
        ),
        None,
    )
    native_ids = (
        raw[identifier_column].astype(str).reset_index(drop=True)
        if identifier_column
        else pd.Series([""] * len(raw), dtype=str)
    )
    member_names = raw["__source_member"].astype(str).reset_index(drop=True)
    source_rows = pd.to_numeric(
        raw["__source_row_number"], errors="raise"
    ).astype(np.int64)
    sample_ids = (
        member_names
        + "::row="
        + source_rows.astype(str)
    )
    features = features.reset_index(drop=True)
    labels = np.asarray(labels, dtype=np.int64)
    result = {
        "role_key": role_key,
        "dataset": canonical_dataset,
        "raw": raw.reset_index(drop=True),
        "X": features,
        "y": labels,
        "categories": categories,
        "sample_id": sample_ids.reset_index(drop=True),
        "native_id": native_ids,
        "native_id_column": identifier_column,
        "member": member_names,
        "source_row_number": source_rows.reset_index(drop=True),
        "member_counts": {
            str(name): int(count)
            for name, count in raw.attrs.get("ingestion", {})
            .get("sampled_rows_by_member", {})
            .items()
        },
        "raw_label_missing_count": int(
            raw[dataset_info["label_col"]].isna().sum()
        ),
        "missing_feature_rows": int(features.isna().any(axis=1).sum()),
        "duplicate_feature_rows": int(features.duplicated().sum()),
    }
    if result["sample_id"].duplicated().any():
        raise RuntimeError(
            f"Reconstructed original row identifiers are not unique for {role_key}."
        )
    return result


def _count_dicts_equal(actual: dict, expected: dict) -> bool:
    try:
        normalized_actual = {str(key): int(value) for key, value in actual.items()}
        normalized_expected = {
            str(key): int(value) for key, value in expected.items()
        }
        return normalized_actual == normalized_expected
    except (AttributeError, TypeError, ValueError):
        return False


def _parse_member_counts(value) -> dict:
    if isinstance(value, dict):
        return {str(key): int(count) for key, count in value.items()}
    if isinstance(value, str) and value.strip():
        parsed = ast.literal_eval(value)
        if not isinstance(parsed, dict):
            raise ValueError("Serialized member counts must contain a dictionary.")
        return {str(key): int(count) for key, count in parsed.items()}
    return {}


def _reconstruct_run(
    experiment: str,
    row: dict,
    run_config: dict,
    dataset_config: dict,
    mapping: dict,
    role_cache: dict,
    phase2_root: Path,
    root: Path,
) -> dict:
    base_features = run_config["feature_mapping"]["base_features"]
    model_features = run_config["feature_mapping"]["model_features"]
    expected_features = harmonised_feature_columns(
        base_features, run_config["feature_mapping"]["feature_set"]
    )
    if model_features != expected_features:
        raise ValueError(
            f"{experiment} feature mapping differs from the saved configuration."
        )

    source_key = run_config["source_role_key"]
    target_key = run_config["target_role_key"]
    cache_entries = []
    for role_key, dataset_name in (
        (source_key, run_config["source"]),
        (target_key, run_config["target"]),
    ):
        cache_key = (
            role_key,
            dataset_name,
            int(run_config["seed"]),
            int(run_config["sampling"]["max_rows_per_dataset"]),
        )
        if cache_key not in role_cache:
            role_cache[cache_key] = _load_role(
                role_key,
                dataset_name,
                run_config,
                dataset_config,
                mapping,
                base_features,
                role_cache,
                root,
            )
        cache_entries.append(role_cache[cache_key])
    source, target = cache_entries

    expected_source_rows = int(row["source_rows"])
    expected_target_rows = int(row["target_rows"])
    if len(source["y"]) != expected_source_rows:
        raise ValueError(
            f"{experiment} source row count mismatch: {len(source['y'])} "
            f"!= {expected_source_rows}."
        )
    if len(target["y"]) != expected_target_rows:
        raise ValueError(
            f"{experiment} target row count mismatch: {len(target['y'])} "
            f"!= {expected_target_rows}."
        )
    if not _count_dicts_equal(
        source["member_counts"], _parse_member_counts(row["source_member_counts"])
    ):
        raise ValueError(f"{experiment} reconstructed source member counts differ from config.")
    if not _count_dicts_equal(target["member_counts"], run_config.get("target_member_counts", {})):
        raise ValueError(f"{experiment} reconstructed target member counts differ from config.")

    groups = pd.util.hash_pandas_object(source["X"], index=False).to_numpy()
    train_idx, validation_idx = source_splits(
        source["X"],
        source["y"],
        seed=int(run_config["seed"]),
        val_size=float(run_config["source_validation"]["validation_fraction"]),
        groups=groups,
    )
    if len(train_idx) != int(row["source_train_rows"]):
        raise ValueError(
            f"{experiment} reconstructed source-train partition has {len(train_idx)} "
            f"rows, expected {row['source_train_rows']}."
        )
    if len(validation_idx) != int(row["source_validation_rows"]):
        raise ValueError(
            f"{experiment} reconstructed source-validation partition has "
            f"{len(validation_idx)} rows, expected {row['source_validation_rows']}."
        )

    prediction_path = _project_path(row["prediction_path"], root)
    predictions = pd.read_csv(prediction_path, keep_default_na=False)
    actual = pd.to_numeric(predictions["actual_label"], errors="raise").to_numpy(dtype=int)
    predicted = pd.to_numeric(
        predictions["predicted_label"], errors="raise"
    ).to_numpy(dtype=int)
    probabilities = pd.to_numeric(
        predictions["attack_probability"], errors="raise"
    ).to_numpy(dtype=float)
    prediction_categories = predictions["attack_category"].astype(str).to_numpy()
    if not np.array_equal(actual, target["y"]):
        mismatch = int(np.flatnonzero(actual != target["y"])[0])
        raise ValueError(
            f"{experiment} saved labels do not align with deterministic target row "
            f"reconstruction (first mismatch at sampled row {mismatch})."
        )
    if not np.array_equal(prediction_categories, target["categories"].to_numpy(dtype=str)):
        mismatch = int(
            np.flatnonzero(
                prediction_categories != target["categories"].to_numpy(dtype=str)
            )[0]
        )
        raise ValueError(
            f"{experiment} saved attack categories do not align with reconstructed "
            f"target rows (first mismatch at sampled row {mismatch})."
        )
    matrix = _read_confusion(_project_path(row["confusion_matrix_path"], root))
    metrics = _prediction_metrics(actual, predicted, probabilities)
    expected_matrix = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    if not np.array_equal(matrix, expected_matrix):
        raise ValueError(f"{experiment} saved predictions and confusion matrix differ.")
    threshold = float(run_config["resolved_source_threshold"])
    if threshold != float(row["threshold"]):
        raise ValueError(f"{experiment} result row and config thresholds differ.")
    if not np.array_equal(predicted, (probabilities >= threshold).astype(int)):
        raise ValueError(f"{experiment} saved predictions do not match the saved threshold.")
    return {
        "experiment": experiment,
        "row": row,
        "config": run_config,
        "source": source,
        "target": target,
        "train_idx": train_idx,
        "validation_idx": validation_idx,
        "predictions": predictions,
        "actual": actual,
        "predicted": predicted,
        "probabilities": probabilities,
        "threshold": threshold,
        "metrics": metrics,
        "matrix": matrix,
    }


def _feature_stats(frame: pd.DataFrame, experiment: str, cohort: str) -> list[dict]:
    rows = []
    for feature in frame.columns:
        values = pd.to_numeric(frame[feature], errors="coerce").to_numpy(dtype=float)
        finite_mask = np.isfinite(values)
        valid = values[finite_mask]
        total = len(values)
        rows.append(
            {
                "experiment": experiment,
                "cohort": cohort,
                "feature": feature,
                "rows": total,
                "valid_count": int(len(valid)),
                "missing_or_nonfinite_count": int(total - len(valid)),
                "missing_or_nonfinite_pct": 100 * (total - len(valid)) / max(total, 1),
                "mean": float(np.mean(valid)) if len(valid) else np.nan,
                "median": float(np.median(valid)) if len(valid) else np.nan,
                "std": float(np.std(valid, ddof=0)) if len(valid) else np.nan,
                "min": float(np.min(valid)) if len(valid) else np.nan,
                "q25": float(np.quantile(valid, 0.25)) if len(valid) else np.nan,
                "q75": float(np.quantile(valid, 0.75)) if len(valid) else np.nan,
                "max": float(np.max(valid)) if len(valid) else np.nan,
                "zero_count": int(np.count_nonzero(valid == 0)),
                "negative_count": int(np.count_nonzero(valid < 0)),
                "zero_pct_valid": (
                    100 * float(np.count_nonzero(valid == 0)) / max(len(valid), 1)
                ),
                "unique_values": int(pd.Series(valid).nunique()) if len(valid) else 0,
                "unique_ratio": (
                    float(pd.Series(valid).nunique() / len(valid)) if len(valid) else np.nan
                ),
            }
        )
    return rows


def _confidence_band(values: np.ndarray) -> np.ndarray:
    return pd.cut(
        np.asarray(values, dtype=float),
        bins=[-np.inf, 0.6, 0.9, np.inf],
        labels=["low", "medium", "high"],
        right=False,
    ).astype(str)


def _error_records(run: dict, kind: str) -> pd.DataFrame:
    target = run["target"]
    if kind == "false_negative":
        mask = (run["actual"] == 1) & (run["predicted"] == 0)
        confidence = 1.0 - run["probabilities"][mask]
        predicted_label = "Benign"
    elif kind == "false_positive":
        mask = (run["actual"] == 0) & (run["predicted"] == 1)
        confidence = run["probabilities"][mask]
        predicted_label = "Attack"
    else:
        raise ValueError(f"Unknown error type: {kind}")
    positions = np.flatnonzero(mask)
    records = pd.DataFrame(
        {
            "experiment": run["experiment"],
            "run_id": run["row"]["run_id"],
            "seed": int(run["row"]["seed"]),
            "sample_id": target["sample_id"].iloc[positions].to_numpy(),
            "native_sample_id": target["native_id"].iloc[positions].to_numpy(),
            "native_id_column": target["native_id_column"] or "",
            "target_member": target["member"].iloc[positions].to_numpy(),
            "source_row_number": target["source_row_number"].iloc[positions].to_numpy(),
            "target_sample_position": positions,
            "actual_label": run["actual"][positions],
            "actual_label_name": [
                CLASS_NAMES[int(value)] for value in run["actual"][positions]
            ],
            "predicted_label": run["predicted"][positions],
            "predicted_label_name": predicted_label,
            "attack_category": target["categories"].iloc[positions].to_numpy(),
            "attack_probability": run["probabilities"][positions],
            "wrong_prediction_confidence": confidence,
            "confidence_band": _confidence_band(confidence),
            "threshold": run["threshold"],
            "error_type": kind,
        }
    )
    feature_rows = target["X"].iloc[positions].reset_index(drop=True)
    return pd.concat([records, feature_rows], axis=1)


def _confidence_rows(run: dict, errors: pd.DataFrame, kind: str) -> list[dict]:
    rows = []
    for band in ("low", "medium", "high"):
        selected = errors.loc[errors["confidence_band"] == band]
        rows.append(
            {
                "experiment": run["experiment"],
                "run_id": run["row"]["run_id"],
                "error_type": kind,
                "confidence_band": band,
                "confidence_definition": (
                    "P(Benign)=1-P(Attack)" if kind == "false_negative" else "P(Attack)"
                ),
                "count": int(len(selected)),
                "percent_of_errors": (
                    100 * len(selected) / max(len(errors), 1)
                ),
                "mean_wrong_prediction_confidence": (
                    float(selected["wrong_prediction_confidence"].mean())
                    if len(selected)
                    else np.nan
                ),
                "median_wrong_prediction_confidence": (
                    float(selected["wrong_prediction_confidence"].median())
                    if len(selected)
                    else np.nan
                ),
                "min_wrong_prediction_confidence": (
                    float(selected["wrong_prediction_confidence"].min())
                    if len(selected)
                    else np.nan
                ),
                "max_wrong_prediction_confidence": (
                    float(selected["wrong_prediction_confidence"].max())
                    if len(selected)
                    else np.nan
                ),
            }
        )
    return rows


def _category_rows(run: dict, source_train: dict) -> list[dict]:
    actual_attack = run["actual"] == 1
    predicted_attack = run["predicted"] == 1
    categories = run["target"]["categories"].to_numpy(dtype=str)
    source_categories = source_train["categories"].iloc[
        run["train_idx"]
    ].to_numpy(dtype=str)
    source_counts = pd.Series(source_categories).value_counts(dropna=False).to_dict()
    rows = []
    for category in sorted(np.unique(categories[actual_attack])):
        is_category = actual_attack & (categories == category)
        detected = int((is_category & predicted_attack).sum())
        support = int(is_category.sum())
        total_predicted_attack = int(predicted_attack.sum())
        category_precision = detected / max(total_predicted_attack, 1)
        category_recall = detected / max(support, 1)
        category_f1 = (
            2 * category_precision * category_recall
            / max(category_precision + category_recall, 1e-12)
        )
        rows.append(
            {
                "experiment": run["experiment"],
                "repository_experiment": run["row"]["repository_experiment"],
                "run_id": run["row"]["run_id"],
                "source_dataset": run["row"]["source"],
                "target_dataset": run["row"]["target"],
                "attack_category": category,
                "total": support,
                "detected": detected,
                "missed": support - detected,
                "attack_recall": category_recall,
                "precision": category_precision,
                "f1": category_f1,
                "category_precision_definition": (
                    "detected samples in this actual category / all binary Attack "
                    "predictions; model does not predict attack categories"
                ),
                "source_training_same_string_count_nonsemantic": int(
                    source_counts.get(category, 0)
                ),
                "source_category_semantic_mapping_verified": False,
                "target_attack_probability_median": float(
                    np.median(run["probabilities"][is_category])
                ),
            }
        )
    return rows


def _attack_representation_rows(run: dict) -> list[dict]:
    cohorts = (
        (
            "source_train",
            run["source"]["categories"].iloc[run["train_idx"]],
            run["source"]["y"][run["train_idx"]],
            run["source"]["dataset"],
        ),
        (
            "source_validation",
            run["source"]["categories"].iloc[run["validation_idx"]],
            run["source"]["y"][run["validation_idx"]],
            run["source"]["dataset"],
        ),
        (
            "target_test",
            run["target"]["categories"],
            run["target"]["y"],
            run["target"]["dataset"],
        ),
    )
    rows = []
    for role, categories, labels, dataset in cohorts:
        values = pd.Series(categories.to_numpy(dtype=str))
        frame = pd.DataFrame({"category": values, "label": labels})
        counts = frame.groupby(["category", "label"], dropna=False).size()
        total = len(frame)
        for (category, label), count in counts.items():
            rows.append(
                {
                    "experiment": run["experiment"],
                    "role": role,
                    "dataset": dataset,
                    "class_type": CLASS_NAMES[int(label)],
                    "category": str(category),
                    "count": int(count),
                    "percent_of_cohort": 100 * int(count) / max(total, 1),
                    "category_taxonomies_directly_comparable": False,
                }
            )
    return rows


def _class_imbalance_rows(run: dict) -> list[dict]:
    cohorts = (
        ("source_train", run["source"]["y"][run["train_idx"]]),
        ("source_validation", run["source"]["y"][run["validation_idx"]]),
        ("target_test", run["actual"]),
    )
    rows = []
    for name, labels in cohorts:
        benign = int((labels == 0).sum())
        attack = int((labels == 1).sum())
        total = len(labels)
        rows.append(
            {
                "experiment": run["experiment"],
                "cohort": name,
                "dataset": (
                    run["row"]["source"] if name != "target_test" else run["row"]["target"]
                ),
                "total_samples": total,
                "benign_samples": benign,
                "attack_samples": attack,
                "benign_pct": 100 * benign / max(total, 1),
                "attack_pct": 100 * attack / max(total, 1),
                "majority_to_minority_ratio": max(benign, attack) / max(min(benign, attack), 1),
                "majority_class": CLASS_NAMES[int(benign < attack)],
                "target_predicted_attack_pct": (
                    100 * float(run["predicted"].mean())
                    if name == "target_test"
                    else np.nan
                ),
            }
        )
    return rows


def _bh_adjust(p_values: list[float]) -> list[float]:
    p = np.asarray(p_values, dtype=float)
    if not len(p):
        return []
    order = np.argsort(p)
    adjusted = np.empty(len(p), dtype=float)
    running_min = 1.0
    n = len(p)
    for reverse_rank in range(n - 1, -1, -1):
        original_index = order[reverse_rank]
        rank = reverse_rank + 1
        running_min = min(running_min, p[original_index] * n / rank)
        adjusted[original_index] = min(running_min, 1.0)
    return adjusted.tolist()


def _psi(source: np.ndarray, target: np.ndarray) -> tuple[float, int]:
    source = source[np.isfinite(source)]
    target = target[np.isfinite(target)]
    if not len(source) or not len(target):
        return np.nan, 0
    quantiles = np.unique(np.quantile(source, np.linspace(0, 1, 11)))
    if len(quantiles) < 2:
        edges = np.array([-np.inf, np.inf])
    else:
        edges = quantiles.astype(float)
        edges[0] = -np.inf
        edges[-1] = np.inf
        edges = np.unique(edges)
    source_counts = np.histogram(source, bins=edges)[0].astype(float)
    target_counts = np.histogram(target, bins=edges)[0].astype(float)
    epsilon = 1e-6
    source_pct = (source_counts + epsilon) / (
        source_counts.sum() + epsilon * len(source_counts)
    )
    target_pct = (target_counts + epsilon) / (
        target_counts.sum() + epsilon * len(target_counts)
    )
    value = np.sum((target_pct - source_pct) * np.log(target_pct / source_pct))
    return float(value), int(len(edges) - 1)


def _ks_statistic(first: np.ndarray, second: np.ndarray) -> float:
    first = np.sort(first)
    second = np.sort(second)
    points = np.unique(np.concatenate([first, second]))
    cdf_first = np.searchsorted(first, points, side="right") / len(first)
    cdf_second = np.searchsorted(second, points, side="right") / len(second)
    return float(np.max(np.abs(cdf_first - cdf_second)))


def _permutation_ks_pvalue(
    first: np.ndarray,
    second: np.ndarray,
    seed: int,
    permutations: int,
    max_sample_size: int,
) -> tuple[float, float, int]:
    first = first[np.isfinite(first)]
    second = second[np.isfinite(second)]
    n = min(len(first), len(second), max_sample_size)
    if n < 2:
        return np.nan, np.nan, n
    rng = np.random.default_rng(seed)
    first_sample = rng.choice(first, size=n, replace=False) if len(first) > n else first
    second_sample = rng.choice(second, size=n, replace=False) if len(second) > n else second
    observed = _ks_statistic(first_sample, second_sample)
    pooled = np.concatenate([first_sample, second_sample])
    exceed = 0
    for _ in range(permutations):
        shuffled = rng.permutation(pooled)
        statistic = _ks_statistic(shuffled[:n], shuffled[n:])
        if statistic >= observed - 1e-15:
            exceed += 1
    p_value = (exceed + 1) / (permutations + 1)
    return observed, float(p_value), n


def _distribution_rows(run: dict, permutation_count: int, test_sample_size: int) -> tuple[list[dict], list[dict]]:
    source = run["source"]["X"].iloc[run["train_idx"]]
    target = run["target"]["X"]
    stats_rows = _feature_stats(source, run["experiment"], "source_train")
    stats_rows.extend(_feature_stats(target, run["experiment"], "target_test"))
    drift_rows = []
    for feature in source.columns:
        source_values = pd.to_numeric(source[feature], errors="coerce").to_numpy(dtype=float)
        target_values = pd.to_numeric(target[feature], errors="coerce").to_numpy(dtype=float)
        source_valid = source_values[np.isfinite(source_values)]
        target_valid = target_values[np.isfinite(target_values)]
        if len(source_valid) == 0 or len(target_valid) == 0:
            raise ValueError(
                f"{run['experiment']} {feature} has no finite source or target values."
            )
        seed_digest = hashlib.sha256(
            f"{run['row']['seed']}:{run['experiment']}:{feature}".encode("utf-8")
        ).hexdigest()
        stable_seed = int(seed_digest[:8], 16)
        ks_sample, permutation_p, test_n = _permutation_ks_pvalue(
            source_valid,
            target_valid,
            seed=stable_seed,
            permutations=permutation_count,
            max_sample_size=test_sample_size,
        )
        max_tie_mass = max(
            float(pd.Series(source_valid).value_counts(normalize=True).iloc[0]),
            float(pd.Series(target_valid).value_counts(normalize=True).iloc[0]),
        )
        psi, psi_bins = _psi(source_valid, target_valid)
        drift_rows.append(
            {
                "experiment": run["experiment"],
                "source_dataset": run["row"]["source"],
                "target_dataset": run["row"]["target"],
                "feature": feature,
                "source_rows": int(len(source)),
                "target_rows": int(len(target)),
                "source_valid": int(len(source_valid)),
                "target_valid": int(len(target_valid)),
                "ks_statistic_full": float(
                    ks_2samp(source_valid, target_valid, method="asymp").statistic
                ),
                "ks_statistic_permutation_sample": ks_sample,
                "ks_permutation_pvalue": permutation_p,
                "ks_permutation_sample_per_group": test_n,
                "ks_permutations": permutation_count,
                "ks_pvalue_method": (
                    "two-sided permutation KS on deterministic equal-size sample; "
                    "valid with ties under exchangeability"
                ),
                "p_value_adjusted_bh": np.nan,
                "wasserstein_distance_raw_units": float(
                    wasserstein_distance(source_valid, target_valid)
                ),
                "psi_source_quantile_bins": psi,
                "psi_bin_count": psi_bins,
                "max_single_value_mass": max_tie_mass,
                "highly_tied_flag": bool(max_tie_mass >= 0.1),
                "source_missing_pct": 100 * (len(source) - len(source_valid)) / max(len(source), 1),
                "target_missing_pct": 100 * (len(target) - len(target_valid)) / max(len(target), 1),
            }
        )
    return stats_rows, drift_rows


def _feature_error_rows(run: dict) -> list[dict]:
    target_features = run["target"]["X"].reset_index(drop=True)
    actual, predicted = run["actual"], run["predicted"]
    groups = (
        ("true_negative", (actual == 0) & (predicted == 0)),
        ("false_positive", (actual == 0) & (predicted == 1)),
        ("false_negative", (actual == 1) & (predicted == 0)),
        ("true_positive", (actual == 1) & (predicted == 1)),
    )
    rows = []
    for group_name, mask in groups:
        rows.extend(
            _feature_stats(
                target_features.iloc[np.flatnonzero(mask)],
                run["experiment"],
                group_name,
            )
        )
    return rows


def _confusion_analysis_rows(run: dict) -> list[dict]:
    matrix = run["matrix"]
    metrics = run["metrics"]
    total = int(matrix.sum())
    rows = []
    for row_index, actual_label in enumerate((0, 1)):
        for column_index, predicted_label in enumerate((0, 1)):
            count = int(matrix[row_index, column_index])
            rows.append(
                {
                    "experiment": run["experiment"],
                    "run_id": run["row"]["run_id"],
                    "actual_class": CLASS_NAMES[actual_label],
                    "predicted_class": CLASS_NAMES[predicted_label],
                    "count": count,
                    "percent_of_all_target_rows": 100 * count / max(total, 1),
                    "percent_of_actual_class": (
                        100 * count / max(int(matrix[row_index].sum()), 1)
                    ),
                    "percent_of_predicted_class": (
                        100 * count / max(int(matrix[:, column_index].sum()), 1)
                    ),
                }
            )
    rows.append(
        {
            "experiment": run["experiment"],
            "run_id": run["row"]["run_id"],
            "actual_class": "ALL",
            "predicted_class": "METRICS",
            **metrics,
        }
    )
    return rows


def _sample_rows(frame: pd.DataFrame, limit: int, seed: int) -> pd.DataFrame:
    if len(frame) <= limit:
        return frame
    return frame.sample(n=limit, random_state=seed)


def _save_confusion_plot(run: dict, path: Path) -> None:
    matrix = run["matrix"]
    normalized = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    fig, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    axis.set_xticks([0, 1], labels=["Predicted Benign", "Predicted Attack"])
    axis.set_yticks([0, 1], labels=["Actual Benign", "Actual Attack"])
    axis.set_title(f"{run['experiment']} — row-normalized confusion matrix")
    for row in range(2):
        for column in range(2):
            axis.text(
                column,
                row,
                f"{matrix[row, column]:,}\n{normalized[row, column]:.1%}",
                ha="center",
                va="center",
                color="black",
            )
    fig.colorbar(image, ax=axis, label="Fraction of actual class")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _save_confusion_comparison(runs: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, len(runs), figsize=(12, 5))
    for axis, run in zip(np.atleast_1d(axes), runs.values()):
        matrix = run["matrix"]
        normalized = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        image = axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
        axis.set_xticks([0, 1], labels=["Benign", "Attack"])
        axis.set_yticks([0, 1], labels=["Benign", "Attack"])
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        axis.set_title(run["experiment"])
        for i in range(2):
            for j in range(2):
                axis.text(
                    j,
                    i,
                    f"{matrix[i, j]:,}\n{normalized[i, j]:.1%}",
                    ha="center",
                    va="center",
                )
    fig.colorbar(image, ax=np.atleast_1d(axes).tolist(), label="Fraction of actual class")
    fig.suptitle("Phase 2 reference-run confusion matrices")
    fig.subplots_adjust(top=0.86, wspace=0.4)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _save_feature_distribution_plot(runs: dict, path: Path, seed: int) -> None:
    first_run = next(iter(runs.values()))
    features = first_run["source"]["X"].columns.tolist()
    fig, axes = plt.subplots(
        len(features), 2 * len(runs), figsize=(18, 3.0 * len(features))
    )
    axes = np.atleast_2d(axes)
    for row_index, feature in enumerate(features):
        for run_index, run in enumerate(runs.values()):
            source_values = pd.to_numeric(
                run["source"]["X"].iloc[run["train_idx"]][feature], errors="coerce"
            ).to_numpy(dtype=float)
            target_values = pd.to_numeric(
                run["target"]["X"][feature], errors="coerce"
            ).to_numpy(dtype=float)
            source_values = source_values[np.isfinite(source_values)]
            target_values = target_values[np.isfinite(target_values)]
            source_sample = _sample_rows(
                pd.DataFrame({"v": source_values}), 25000, seed
            )["v"].to_numpy()
            target_sample = _sample_rows(
                pd.DataFrame({"v": target_values}), 25000, seed + 1
            )["v"].to_numpy()
            transform = lambda values: np.sign(values) * np.log1p(np.abs(values))
            hist_axis = axes[row_index, 2 * run_index]
            box_axis = axes[row_index, 2 * run_index + 1]
            source_plot = transform(source_sample)
            target_plot = transform(target_sample)
            hist_axis.hist(
                source_plot,
                bins=50,
                density=True,
                histtype="step",
                linewidth=1.5,
                label=f"{run['row']['source']} source train",
            )
            hist_axis.hist(
                target_plot,
                bins=50,
                density=True,
                histtype="step",
                linewidth=1.5,
                label=f"{run['row']['target']} target",
            )
            hist_axis.set_title(f"{run['experiment']}: {feature} density")
            hist_axis.set_xlabel("signed log1p(feature)")
            hist_axis.set_ylabel("Density")
            hist_axis.legend(fontsize=8)
            box_axis.boxplot(
                [source_plot, target_plot],
                orientation="horizontal",
                showfliers=False,
            )
            box_axis.set_yticks(
                [1, 2],
                labels=[f"{run['row']['source']} source", f"{run['row']['target']} target"],
            )
            box_axis.set_title(f"{run['experiment']}: {feature} boxplot")
            box_axis.set_xlabel("signed log1p(feature)")
    fig.suptitle(
        "Source-train vs target distributions (density and boxplots; deterministic display samples)"
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_feature_error_distribution(
    runs: dict, path: Path, seed: int
) -> None:
    first_run = next(iter(runs.values()))
    features = first_run["source"]["X"].columns.tolist()
    fig, axes = plt.subplots(
        len(runs), len(features), figsize=(4.0 * len(features), 4.5 * len(runs))
    )
    axes = np.atleast_2d(axes)
    for row_index, run in enumerate(runs.values()):
        actual, predicted = run["actual"], run["predicted"]
        groups = (
            ("TN", (actual == 0) & (predicted == 0)),
            ("FP", (actual == 0) & (predicted == 1)),
            ("FN", (actual == 1) & (predicted == 0)),
            ("TP", (actual == 1) & (predicted == 1)),
        )
        for column_index, feature in enumerate(features):
            axis = axes[row_index, column_index]
            box_data = []
            labels = []
            for group_index, (name, mask) in enumerate(groups):
                values = pd.to_numeric(
                    run["target"]["X"].loc[mask, feature], errors="coerce"
                ).to_numpy(dtype=float)
                values = values[np.isfinite(values)]
                sample = _sample_rows(
                    pd.DataFrame({"v": values}),
                    5000,
                    seed + group_index,
                )["v"].to_numpy()
                box_data.append(np.sign(sample) * np.log1p(np.abs(sample)))
                labels.append(name)
            axis.boxplot(box_data, tick_labels=labels, showfliers=False)
            axis.set_title(f"{run['experiment']}: {feature}")
            axis.set_ylabel("signed log1p(feature)")
            axis.tick_params(axis="x", labelrotation=25)
    fig.suptitle("Target feature distributions by binary outcome group")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_drift_heatmap(drift: pd.DataFrame, path: Path) -> None:
    features = drift["feature"].drop_duplicates().tolist()
    experiments = drift["experiment"].drop_duplicates().tolist()
    matrix = np.full((len(features), len(experiments)), np.nan, dtype=float)
    for i, feature in enumerate(features):
        for j, experiment in enumerate(experiments):
            values = drift.loc[
                (drift["feature"] == feature) & (drift["experiment"] == experiment),
                "psi_source_quantile_bins",
            ]
            if len(values):
                matrix[i, j] = float(values.iloc[0])
    fig, axis = plt.subplots(figsize=(8, max(4, 0.7 * len(features))))
    image = axis.imshow(np.nan_to_num(matrix, nan=0.0), cmap="YlOrRd", aspect="auto")
    axis.set_xticks(range(len(experiments)), labels=experiments)
    axis.set_yticks(range(len(features)), labels=features)
    axis.set_title("Population Stability Index (source-derived bins)")
    for i in range(len(features)):
        for j in range(len(experiments)):
            if np.isfinite(matrix[i, j]):
                axis.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center")
    fig.colorbar(image, ax=axis, label="PSI")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _save_class_distribution_plots(runs: dict, attack_rows: list[dict], plots_dir: Path) -> None:
    fig, axes = plt.subplots(1, len(runs), figsize=(14, 6))
    for axis, run in zip(np.atleast_1d(axes), runs.values()):
        rows = [
            item
            for item in attack_rows
            if item["experiment"] == run["experiment"]
            and item["role"] == "target_test"
            and item["class_type"] == "Attack"
        ]
        rows.sort(key=lambda item: item["count"], reverse=True)
        axis.barh(
            [item["category"] for item in rows][::-1],
            [item["count"] for item in rows][::-1],
            color="#2b6cb0",
        )
        axis.set_title(f"{run['experiment']} target attack categories")
        axis.set_xlabel("Samples")
        axis.tick_params(axis="y", labelsize=8)
    fig.suptitle("Dataset-specific attack categories (taxonomies not merged)")
    fig.tight_layout()
    plots_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(plots_dir / "attack_class_distribution.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(runs), figsize=(11, 5))
    for axis, run in zip(np.atleast_1d(axes), runs.values()):
        cohorts = [
            ("source train", run["source"]["y"][run["train_idx"]]),
            ("target", run["actual"]),
        ]
        benign_pct = [100 * float((labels == 0).mean()) for _, labels in cohorts]
        attack_pct = [100 * float((labels == 1).mean()) for _, labels in cohorts]
        x = np.arange(len(cohorts))
        axis.bar(x, benign_pct, label="Benign", color="#6baed6")
        axis.bar(x, attack_pct, bottom=benign_pct, label="Attack", color="#ef6548")
        axis.set_xticks(x, labels=[name for name, _ in cohorts])
        axis.set_ylim(0, 100)
        axis.set_ylabel("Percent of cohort")
        axis.set_title(run["experiment"])
        axis.legend()
    fig.suptitle("Source-train vs target class prevalence")
    fig.tight_layout()
    fig.savefig(plots_dir / "class_distribution_comparison.png", dpi=160)
    plt.close(fig)


def _local_shap_profiles(
    run: dict, model_path: Path, seed: int, samples_per_error: int
) -> tuple[list[dict], list[dict]]:
    system = joblib.load(model_path)
    if not hasattr(system.clf, "feature_importances_"):
        raise TypeError(
            f"Saved classifier for {run['experiment']} has no feature_importances_."
        )
    features = run["source"]["X"].columns.tolist()
    importances = np.asarray(system.clf.feature_importances_, dtype=float)
    if len(importances) != len(features):
        raise ValueError(
            f"{run['experiment']} model importance count differs from configured features."
        )
    importance_rows = [
        {
            "experiment": run["experiment"],
            "run_id": run["row"]["run_id"],
            "feature": feature,
            "random_forest_gini_importance": float(importance),
            "shap_mean_abs_fn": np.nan,
            "shap_mean_signed_fn": np.nan,
            "shap_n_fn": 0,
            "shap_mean_abs_fp": np.nan,
            "shap_mean_signed_fp": np.nan,
            "shap_n_fp": 0,
            "shap_output_explained": (
                "saved RF class-1 probability before isotonic calibration"
            ),
        }
        for feature, importance in zip(features, importances)
    ]
    from src.explainability.shap_explainer import RFShap

    rng = np.random.default_rng(seed)
    source_train = run["source"]["X"].iloc[run["train_idx"]]
    bg_count = min(100, len(source_train))
    bg_idx = rng.choice(len(source_train), size=bg_count, replace=False)
    background = system.pre.transform(source_train.iloc[bg_idx])
    explainer = RFShap(system.clf, background, max_bg=bg_count, seed=seed)
    error_profiles = []
    for kind in ("false_negative", "false_positive"):
        error_frame = _error_records(run, kind)
        error_positions = error_frame["target_sample_position"].to_numpy(dtype=int)
        n = min(samples_per_error, len(error_positions))
        if n == 0:
            continue
        local_rng = np.random.default_rng(seed + (1 if kind == "false_negative" else 2))
        chosen = np.sort(local_rng.choice(error_positions, size=n, replace=False))
        target_features = run["target"]["X"].iloc[chosen]
        transformed = system.pre.transform(target_features)
        shap_values = explainer.phi(transformed)
        lookup = error_frame.set_index("target_sample_position")
        for local_index, target_position in enumerate(chosen):
            error = lookup.loc[int(target_position)]
            for feature_index, feature in enumerate(features):
                shap_value = float(shap_values[local_index, feature_index])
                error_profiles.append(
                    {
                        "experiment": run["experiment"],
                        "run_id": run["row"]["run_id"],
                        "error_type": kind,
                        "sample_id": error["sample_id"],
                        "target_sample_position": int(target_position),
                        "attack_probability": float(error["attack_probability"]),
                        "threshold": run["threshold"],
                        "feature": feature,
                        "raw_feature_value": float(
                            run["target"]["X"].iloc[target_position][feature]
                        ),
                        "shap_value": shap_value,
                    }
                )
        selected_shap = np.asarray(shap_values, dtype=float)
        abs_mean = np.mean(np.abs(selected_shap), axis=0)
        signed_mean = np.mean(selected_shap, axis=0)
        error_suffix = "fn" if kind == "false_negative" else "fp"
        for index, row in enumerate(importance_rows):
            row[f"shap_mean_abs_{error_suffix}"] = float(abs_mean[index])
            row[f"shap_mean_signed_{error_suffix}"] = float(signed_mean[index])
            row[f"shap_n_{error_suffix}"] = int(n)
    return importance_rows, error_profiles


def _root_cause_rows(runs: dict, drift: pd.DataFrame, imbalance: pd.DataFrame) -> list[dict]:
    rows = []
    for experiment, run in runs.items():
        threshold = run["threshold"]
        fn_mask = (run["actual"] == 1) & (run["predicted"] == 0)
        fp_mask = (run["actual"] == 0) & (run["predicted"] == 1)
        fn_probability = run["probabilities"][fn_mask]
        fp_probability = run["probabilities"][fp_mask]
        near_fn = (
            float(((fn_probability >= threshold - 0.05) & (fn_probability < threshold)).mean())
            if len(fn_probability)
            else np.nan
        )
        near_fp = (
            float(((fp_probability >= threshold) & (fp_probability <= threshold + 0.05)).mean())
            if len(fp_probability)
            else np.nan
        )
        source_attack_pct = float(
            run["source"]["y"][run["train_idx"]].mean() * 100
        )
        target_attack_pct = float(run["actual"].mean() * 100)
        feature_drift = drift.loc[drift["experiment"] == experiment]
        if len(feature_drift):
            top = feature_drift.sort_values(
                "psi_source_quantile_bins", ascending=False
            ).iloc[0]
            top_feature_evidence = (
                f"Highest PSI is {top['feature']}={top['psi_source_quantile_bins']:.4f}; "
                f"Wasserstein={top['wasserstein_distance_raw_units']:.6g}."
            )
        else:
            top_feature_evidence = "No complete feature drift rows were available."
        max_missing = max(
            float(run["source"]["X"].iloc[run["train_idx"]].isna().mean().mean()),
            float(run["target"]["X"].isna().mean().mean()),
        )
        categories_source = set(
            run["source"]["categories"].iloc[run["train_idx"]].astype(str)
        )
        categories_target = set(
            run["target"]["categories"].astype(str)[run["actual"] == 1]
        )
        target_only_text = sorted(categories_target - categories_source)
        findings = [
            (
                "class_prevalence_shift",
                "measured_association",
                "high" if abs(source_attack_pct - target_attack_pct) >= 10 else "moderate",
                (
                    f"Source-train attack prevalence {source_attack_pct:.3f}% vs target "
                    f"{target_attack_pct:.3f}% (difference {target_attack_pct-source_attack_pct:+.3f} pp). "
                    "This is measured; aggregate data do not establish it as the sole cause."
                ),
                abs(source_attack_pct - target_attack_pct) >= 10,
                "Test prior-shift-aware calibration on source-only validation without using target labels.",
            ),
            (
                "feature_distribution_shift",
                "measured_association",
                "high" if len(feature_drift) and float(feature_drift["psi_source_quantile_bins"].max()) >= 0.25 else "moderate",
                top_feature_evidence
                + " PSI thresholds are descriptive heuristics; the shift is not proof of causal impact.",
                bool(len(feature_drift)),
                "Run controlled feature ablations or domain-robust evaluation while preserving target holdout labels.",
            ),
            (
                "threshold_sensitivity",
                "measured_diagnostic",
                "high",
                (
                    f"At the saved source-selected threshold {threshold:.2f}, "
                    f"{near_fn:.2%} of FNs have p(Attack) within 0.05 below threshold; "
                    f"{near_fp:.2%} of FPs lie within 0.05 above it. This is post-hoc "
                    "diagnostic only; no target threshold was selected."
                ),
                True,
                "Evaluate threshold trade-offs on source validation and report target only once per locked threshold.",
            ),
            (
                "attack_category_representation",
                "unresolved",
                "high",
                (
                    f"{len(target_only_text)} target attack-category strings are absent from "
                    "the source-train category strings. Dataset taxonomies differ and no "
                    "verified crosswalk exists, so this is not confirmation of missing semantic training classes."
                ),
                False,
                "Create and validate a dataset-specific attack taxonomy crosswalk before making representation claims.",
            ),
            (
                "feature_semantic_mismatch",
                "not_established",
                "moderate",
                (
                    "Saved mapping marks the three base features as equivalent/transformable "
                    "for this pair. Statistical shift is measured, but a semantic mapping defect "
                    "has not been demonstrated."
                ),
                False,
                "Audit raw flow definitions/units and capture-tool semantics before changing mapping.",
            ),
            (
                "data_quality",
                "measured_screen",
                "low" if max_missing == 0 else "moderate",
                (
                    f"Maximum missing/non-finite fraction over harmonized source-train and "
                    f"target features is {100*max_missing:.4f}%. Labels/categories and invalid "
                    "values are separately enumerated in the artifact/feature reports."
                ),
                max_missing > 0,
                "Investigate any nonzero missing, non-finite, negative-count, or unknown-label rows before cleaning.",
            ),
            (
                "model_capacity_or_algorithm",
                "untested",
                "unknown",
                (
                    "This phase uses one saved Random Forest per direction and does not compare "
                    "alternative model families or retrain. Model limitation as a root cause is unproven."
                ),
                False,
                "Use a future controlled source-only comparison; do not infer algorithmic cause from target errors alone.",
            ),
        ]
        for cause, status, severity, evidence, supported, recommendation in findings:
            rows.append(
                {
                    "experiment": experiment,
                    "cause": cause,
                    "evidence_status": status,
                    "severity": severity,
                    "supported_by_measurement": supported,
                    "affected_samples": int(
                        run["metrics"]["fn"] if cause == "attack_category_representation"
                        else run["metrics"]["rows"]
                    ),
                    "evidence": evidence,
                    "recommended_follow_up": recommendation,
                }
            )
    return rows


def _write_markdown_reports(
    runs: dict,
    audit_summary: dict,
    drift: pd.DataFrame,
    root_causes: pd.DataFrame,
    category_metrics: pd.DataFrame,
    fp_by_member: pd.DataFrame,
    imbalance: pd.DataFrame,
    feature_stats: pd.DataFrame,
    feature_errors: pd.DataFrame,
    feature_importance: pd.DataFrame,
    output_root: Path,
    docs_path: Path,
) -> None:
    result_lines = [
        "# Phase 2 Step 2 — Error Analysis",
        "",
        "## Scope",
        "",
        "This analysis uses only the saved seed-11 Phase 2 predictions for CIC-IDS2017 and "
        "UNSW-NB15. It does not retrain models, change the baseline thresholds, or use target "
        "labels for fitting or threshold selection. Target labels are used only for post-hoc "
        "error analysis. The source partitions and target reservoir samples were reconstructed "
        "from the configured archive members and verified against saved labels, categories, "
        "member counts, thresholds, and confusion matrices.",
        "",
        f"Artifact audit: {audit_summary['selected_runs_passed']} selected reference runs passed; "
        f"{audit_summary['excluded_historical_runs']} complete historical run(s) were excluded "
        f"from reference analysis, and {audit_summary['excluded_incomplete_runs']} incomplete "
        "historical run(s) remain flagged in the audit.",
        "",
        "The attached confusion matrix is the preserved initial E1 run (threshold 0.43, "
        "run ID `20261126T050313943120Z`). It is not the corrected reference E1 run. "
        "The analysis selects corrected E1 `20261126T051221890637Z` (threshold 0.49) and "
        "E2 `20261126T050313943120Z` (repository E3, threshold 0.89).",
        "",
        "## Baseline artifact verification",
        "",
        "| Experiment | Run ID | Direction | Threshold | Target rows | Prediction alignment |",
        "|---|---|---|---:|---:|---|",
    ]
    for experiment, run in runs.items():
        result_lines.append(
        f"| {experiment} | `{run['row']['run_id']}` | "
        f"{run['row']['source']} → {run['row']['target']} | "
        f"{run['threshold']:.2f} | {run['metrics']['rows']:,} | "
        "Saved labels/categories and confusion matrix matched reconstructed sample |"
        )
    result_lines.extend(
        [
        "",
        "The saved prediction CSVs contain no sample-ID column. The analysis reread "
        "configured archive members without extraction and reconstructed target rows using "
        "the same seeded reservoir sampler. It attached each row's archive member and "
        "zero-based row offset within that member (and native `id`/`Flow ID` where available). "
        "Labels, category strings, row counts, member counts, source split sizes, threshold "
        "decisions, confusion matrices, and saved aggregate metric tables were checked. "
        "Every selected reference run passed these checks.",
        "",
        "The initial default-parameter E1 row has saved artifacts and is included in the audit, "
        "but it is not the selected reference run. Its confusion matrix belongs to that initial "
        "attempt and is not used for corrected E1 analysis.",
        "",
        "## Measured error summary",
        "",
        "| Experiment | Accuracy | Macro-F1 | Attack recall | FPR | FNR | TN | FP | FN | TP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for exp, run in runs.items():
        m = run["metrics"]
        result_lines.append(
            f"| {exp} | {m['accuracy']:.4%} | {m['macro_f1']:.4%} | "
            f"{m['attack_recall']:.4%} | {m['fpr']:.4%} | {m['fnr']:.4%} | "
            f"{m['tn']:,} | {m['fp']:,} | {m['fn']:,} | {m['tp']:,} |"
        )
    result_lines.extend(
        [
            "",
        "## False negatives and attack-category recall",
            "",
        "| Experiment | Target attack rows | Detected | Missed (FN) | Attack recall | FNR |",
        "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for experiment, run in runs.items():
        m = run["metrics"]
        result_lines.append(
        f"| {experiment} | {m['fn'] + m['tp']:,} | {m['tp']:,} | {m['fn']:,} | "
        f"{m['attack_recall']:.3%} | {m['fnr']:.3%} |"
        )
    result_lines.extend(
        [
        "",
        "Lowest-recall target attack categories (each dataset's taxonomy is kept separate):",
        "",
        "| Experiment | Category | Support | Detected | Missed | Recall |",
        "|---|---|---:|---:|---:|---:|",
        ]
    )
    for experiment in runs:
        subset = category_metrics.loc[
            category_metrics["experiment"] == experiment
        ].sort_values(["attack_recall", "total", "attack_category"]).head(5)
        for _, row in subset.iterrows():
            result_lines.append(
                f"| {experiment} | {row['attack_category']} | {int(row['total']):,} | "
                f"{int(row['detected']):,} | {int(row['missed']):,} | "
                f"{row['attack_recall']:.3%} |"
            )
    result_lines.extend(
        [
        "",
        "Attack-category precision and F1 are reported in the CSV as a binary-attack "
        "retrieval proxy: detected samples in that actual category divided by all binary "
        "Attack predictions. The model predicts only Benign/Attack, so these are not "
        "category-classifier precision/F1 scores.",
        "",
        "## False positives and confidence",
        "",
        "| Experiment | Benign rows | False positives | FPR | Benign precision | Benign recall | FDR | FP / 1,000 benign |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for experiment, run in runs.items():
        m = run["metrics"]
        result_lines.append(
        f"| {experiment} | {m['tn']+m['fp']:,} | {m['fp']:,} | "
        f"{m['fpr']:.3%} | {m['benign_precision']:.3%} | "
        f"{m['benign_recall']:.3%} | {m['false_discovery_rate']:.3%} | "
        f"{m['false_positives_per_1000_benign']:.2f} |"
        )
    result_lines.extend(
        [
        "",
        "False-positive archive-member counts and rates are in `false_positive_by_member.csv`. "
        "Confidence bands use the wrong-class probability: for FNs, P(Benign)=1−P(Attack); "
        "for FPs, P(Attack). Bands are low <0.60, medium [0.60, 0.90), and high ≥0.90. "
        "These fixed bins describe confidence; they do not recalibrate the model.",
        "",
        "## Confusion-matrix interpretation",
        "",
        "Each confusion-matrix PNG shows row-normalized percentages and raw counts. "
        "`confusion_matrix_analysis.csv` includes percentages of all target rows, the actual "
        "class, and the predicted class. Correctness is evaluated from the preserved saved "
        "binary predictions.",
        "",
        "## Feature-level error investigation",
        "",
        "`feature_error_comparison.csv` reports mean, median, standard deviation, min/max, "
        "quartiles, missing/non-finite share, zero share, and unique values for target TN/FP/FN/TP "
        "groups. `feature_distribution_statistics.csv` provides the same statistics for the "
        "exact source-train and target cohorts. These are associations, not causal effects.",
        "",
        "The saved Random Forests support `feature_importances_` and TreeSHAP. "
        "`feature_importance.csv` contains global Gini importance and local SHAP summaries; "
        "`false_negative_feature_profiles.csv` and `false_positive_feature_profiles.csv` "
        "contain deterministic local examples. SHAP explains the saved RF's uncalibrated "
        "class-1 probability, not the calibrated probability or the QACS risk score.",
        "",
        "| Experiment | Feature | FN median | TP median | Median gap / target IQR |",
        "|---|---|---:|---:|---:|",
        ]
    )
    for experiment in runs:
        group_stats = feature_errors.loc[
            (feature_errors["experiment"] == experiment)
            & feature_errors["cohort"].isin(["false_negative", "true_positive"])
        ].pivot(index="feature", columns="cohort", values="median")
        target_stats = feature_stats.loc[
            (feature_stats["experiment"] == experiment)
            & (feature_stats["cohort"] == "target_test")
        ].set_index("feature")
        if {"false_negative", "true_positive"} <= set(group_stats.columns):
            contrasts = []
            for feature, values in group_stats.iterrows():
                iqr = float(
                    target_stats.loc[feature, "q75"]
                    - target_stats.loc[feature, "q25"]
                )
                median_gap = float(
                    values["false_negative"] - values["true_positive"]
                )
                contrasts.append(
                    (
                        feature,
                        float(values["false_negative"]),
                        float(values["true_positive"]),
                        median_gap / iqr if iqr else np.nan,
                    )
                )
            contrasts.sort(
                key=lambda row: (
                    -abs(row[3]) if np.isfinite(row[3]) else float("inf"),
                    row[0],
                )
            )
            for feature, fn_median, tp_median, scaled_gap in contrasts[:3]:
                result_lines.append(
                    f"| {experiment} | {feature} | {fn_median:.6g} | "
                    f"{tp_median:.6g} | {scaled_gap:.4g} |"
                )
    result_lines.extend(
        [
            "",
            "Median contrasts are descriptive. A feature's association with an error group "
            "does not establish that it caused the prediction.",
            "",
            "| Experiment | Top saved-RF Gini features | Top local-SHAP FN features | Top local-SHAP FP features |",
            "|---|---|---|---|",
        ]
    )
    for experiment in runs:
        importance = feature_importance.loc[
            feature_importance["experiment"] == experiment
        ]
        gini_top = importance.sort_values(
            "random_forest_gini_importance", ascending=False
        ).head(3)
        fn_top = importance.sort_values("shap_mean_abs_fn", ascending=False).head(3)
        fp_top = importance.sort_values("shap_mean_abs_fp", ascending=False).head(3)
        result_lines.append(
            f"| {experiment} | "
            + ", ".join(
                f"{item.feature} ({item.random_forest_gini_importance:.3f})"
                for item in gini_top.itertuples()
            )
            + " | "
            + ", ".join(
                f"{item.feature} ({item.shap_mean_abs_fn:.4g})"
                for item in fn_top.itertuples()
            )
            + " | "
            + ", ".join(
                f"{item.feature} ({item.shap_mean_abs_fp:.4g})"
                for item in fp_top.itertuples()
            )
            + " |"
        )
    result_lines.extend(
        [
            "",
            "## False-positive concentration by archive member",
            "",
            "| Experiment | Target member | Benign rows | False positives | FPR |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for _, row in fp_by_member.sort_values(
        ["experiment", "false_positives"], ascending=[True, False]
    ).iterrows():
        result_lines.append(
            f"| {row['experiment']} | {row['target_member']} | "
            f"{int(row['benign_rows']):,} | {int(row['false_positives']):,} | "
            f"{row['false_positive_rate']:.3%} |"
        )
    result_lines.extend(
        [
            "",
        "## Cross-dataset feature distribution and imbalance",
        "",
        "| Experiment | Feature | Full-sample KS D | Permutation p (sampled) | BH-adjusted p | Wasserstein | Source-bin PSI |",
        "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for experiment in runs:
        subset = drift.loc[drift["experiment"] == experiment].sort_values(
            "psi_source_quantile_bins", ascending=False
        ).head(3)
        for _, row in subset.iterrows():
            result_lines.append(
                f"| {experiment} | {row['feature']} | {row['ks_statistic_full']:.4f} | "
                f"{row['ks_permutation_pvalue']:.4g} | {row['p_value_adjusted_bh']:.4g} | "
                f"{row['wasserstein_distance_raw_units']:.5g} | "
                f"{row['psi_source_quantile_bins']:.4f} |"
            )
    result_lines.extend(
        [
        "",
        "The KS p-values use a deterministic equal-size sample and permutation test, which "
        "handles ties; full-partition KS D, Wasserstein distance, and source-quantile PSI are "
        "also reported. BH correction covers all feature-direction tests in this run. "
        "Source quantile bins are fixed per source feature, with smoothing for empty bins. "
        "PSI magnitude cutoffs are descriptive heuristics, not significance tests.",
        "",
        "| Experiment | Cohort | Dataset | Benign % | Attack % | Majority/minority ratio |",
        "|---|---|---|---:|---:|---:|",
        ]
    )
    for _, row in imbalance.iterrows():
        result_lines.append(
        f"| {row['experiment']} | {row['cohort']} | {row['dataset']} | "
        f"{row['benign_pct']:.3f}% | {row['attack_pct']:.3f}% | "
        f"{row['majority_to_minority_ratio']:.3f} |"
        )
    result_lines.extend(
        [
        "",
        "`attack_representation.csv` lists source-train, source-validation, and target "
        "categories with counts. Category names are not treated as a verified mapping between "
        "CIC-IDS2017 and UNSW-NB15.",
        "",
        "## Evidence-based root-cause findings",
        "",
        "- Prevalence differences and measured feature drift are confirmed observations. Their "
        "individual causal contributions to the errors are not established by this analysis.",
        "- Target categories absent by exact text from source category strings are not proof of "
        "missing semantic classes because the two taxonomies lack a verified crosswalk.",
        "- A mapping defect and a Random Forest capacity limitation are not established. The "
        "saved mapping marks the three base features as equivalent/transformable; no model "
        "family or feature-removal comparison was run in this analysis.",
        "- Threshold proximity is diagnostic only. The saved source-only threshold is unchanged; "
        "no target-label threshold optimization was performed.",
        "",
        "| Experiment | Candidate | Status | Severity | Evidence |",
        "|---|---|---|---|---|",
        ]
    )
    for _, row in root_causes.iterrows():
        evidence = str(row["evidence"]).replace("|", "\\|")
        result_lines.append(
        f"| {row['experiment']} | {row['cause']} | {row['evidence_status']} | "
        f"{row['severity']} | {evidence} |"
        )
    result_lines.extend(
        [
        "",
        "## Recommended next experiments (not implemented here)",
        "",
        "1. Validate a dataset-specific category crosswalk and report unseen/rare categories "
        "without merging unverified labels.",
        "2. Compare source-only calibration/threshold objectives under predeclared operating "
        "constraints; retain target labels for final one-time evaluation.",
        "3. Test feature compatibility and controlled feature ablations against the measured "
        "drift, preserving the current target split as holdout.",
        "4. Evaluate class-representation strategies only in source train/validation and compare "
        "against this saved baseline; do not infer a gain from target-only tuning.",
        "",
        "## Limitations, commands, and outputs",
        "",
        "- One seed and one model per direction; no confidence intervals or claims of "
        "cross-seed reliability.",
        "- Saved probabilities and predictions are used unchanged. The fitted models are loaded "
        "only for feature importance and SHAP; no model is fit and no new predictions are "
        "substituted for saved outputs.",
        "- No archive was extracted or modified. Archive paths and baseline-recorded hashes are "
        "saved in `metadata/analysis_config.json`; current archive byte sizes and reconstructed "
        "sample alignments were checked. Full archive hashes were not recomputed to avoid "
        "another sequential read of the very large UNSW archive.",
        "",
        "Command:",
        "",
        "```text",
        "python -B scripts/run_phase2_error_analysis.py --experiments E1 E2",
        "```",
        "",
        "The required CSVs, plots, configuration, and run log are under "
        "`results/phase2/error_analysis/`. The report is saved at `docs/phase2_error_analysis.md`.",
        "",
        ]
    )
    report = "\n".join(result_lines)
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "root_cause_analysis.md").write_text(report, encoding="utf-8")
    docs_path.parent.mkdir(parents=True, exist_ok=True)
    docs_path.write_text(report, encoding="utf-8")


def run_analysis(
    experiments: list[str],
    permutation_count: int,
    test_sample_size: int,
    shap_samples_per_error: int,
    output_root: Path,
    docs_path: Path,
    root: Path = ROOT,
) -> dict:
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    phase2_root = root / "results" / "phase2"
    metadata_dir = output_root / "metadata"
    plots_dir = output_root / "plots"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    log_path = metadata_dir / "analysis_run.log"
    log_path.write_text("", encoding="utf-8")
    _log(log_path, "Starting saved-prediction Phase 2 error analysis.")

    baseline_path = phase2_root / "baseline_results.csv"
    per_class_path = phase2_root / "per_class_metrics.csv"
    category_path = phase2_root / "attack_category_recall.csv"
    dataset_config_path = root / "configs" / "dataset_config.yaml"
    mapping_path = root / "configs" / "feature_mapping.yaml"
    baseline_frame, all_rows = _load_completed_rows(baseline_path)
    if any(experiment not in EXPECTED_DIRECTIONS for experiment in experiments):
        raise ValueError(f"Only Phase 2 E1/E2 are supported: {experiments}")
    reference_rows = _select_reference_runs(all_rows, phase2_root)
    reference_rows = {exp: reference_rows[exp] for exp in experiments}

    audit_rows = _audit_rows(all_rows, reference_rows, phase2_root, root)
    audit_frame = pd.DataFrame(audit_rows)
    audit_csv_path = output_root / "artifact_audit.csv"
    audit_json_path = output_root / "artifact_audit.json"
    _write_csv(audit_csv_path, audit_frame)
    selected_audit = audit_frame.loc[audit_frame["selected_for_analysis"]]
    failed_selected = selected_audit.loc[selected_audit["status"] != "ready_for_reconstruction"]
    if len(failed_selected):
        _write_json(
            audit_json_path,
            {
                "status": "failed",
                "selected_runs": selected_audit.to_dict(orient="records"),
                "all_completed_runs": audit_rows,
            },
        )
        raise RuntimeError(
            "Selected baseline artifacts failed preflight; see artifact_audit.csv/json."
        )

    dataset_config = load_yaml(dataset_config_path)
    mapping = load_mapping(str(mapping_path))
    run_configs = {
        exp: load_json(_config_path(row, phase2_root))
        for exp, row in reference_rows.items()
    }
    input_paths = [
        baseline_path,
        per_class_path,
        category_path,
        dataset_config_path,
        mapping_path,
    ]
    for exp, row in reference_rows.items():
        config_path = _config_path(row, phase2_root)
        input_paths.extend(
            [
                config_path,
                _project_path(row["prediction_path"], root),
                _project_path(row["confusion_matrix_path"], root),
                _project_path(row["model_path"], root),
                _project_path(row["leakage_audit_path"], root),
            ]
        )
    input_checksums = {}
    for path in input_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Required error-analysis input is missing: {path}")
        input_checksums[str(path.resolve())] = _sha256(path)

    archive_provenance = {}
    for experiment, config in run_configs.items():
        for dataset_name, info in config["datasets"].items():
            archive = info["archive"]
            archive_path = _project_path(archive["archive"], root)
            if not archive_path.is_file():
                raise FileNotFoundError(
                    f"{experiment} configured archive is missing: {archive_path}"
                )
            current_bytes = archive_path.stat().st_size
            if current_bytes != int(archive["bytes"]):
                raise RuntimeError(
                    f"{experiment} archive size differs from the baseline config: "
                    f"{archive_path}"
                )
            archive_provenance[f"{experiment}:{dataset_name}"] = {
                "path": str(archive_path.resolve()),
                "bytes": current_bytes,
                "sha256": archive["sha256"],
                "sha256_source": "recorded Phase 2 baseline configuration",
                "rehashed_for_analysis": False,
                "integrity_check_at_baseline": archive.get("integrity_check"),
            }

    role_cache = {}
    runs = {}
    for experiment, row in reference_rows.items():
        _log(log_path, f"Reconstructing {experiment} target/source rows from archived members.")
        runs[experiment] = _reconstruct_run(
            experiment,
            row,
            run_configs[experiment],
            dataset_config,
            mapping,
            role_cache,
            phase2_root,
            root,
        )
        per_class_matches, category_matches = _verify_saved_metric_tables(
            runs[experiment], per_class_path, category_path
        )
        selected_record = next(
            item for item in audit_rows if _run_key(item) == _run_key(row)
        )
        selected_record.update(
            {
                "target_rows_reconstructed": len(runs[experiment]["target"]["y"]),
                "target_labels_match_saved_predictions": True,
                "target_categories_match_saved_predictions": True,
                "source_member_counts_match_config": True,
                "target_member_counts_match_config": True,
                "source_train_rows_match_config": True,
                "source_validation_rows_match_config": True,
                "reconstructed_sample_id_unique": True,
                "reconstructed_native_id_column": (
                    runs[experiment]["target"]["native_id_column"] or ""
                ),
                "target_raw_labels_missing": (
                    runs[experiment]["target"]["raw_label_missing_count"]
                ),
                "saved_per_class_metrics_match": per_class_matches,
                "saved_attack_category_recall_match": category_matches,
                "status": (
                    "passed" if per_class_matches and category_matches else "failed"
                ),
            }
        )
        if not per_class_matches:
            selected_record["issues"].append("saved_per_class_metrics_mismatch")
        if not category_matches:
            selected_record["issues"].append("saved_attack_category_recall_mismatch")
        _log(
            log_path,
            f"{experiment} alignment verified: target labels/categories, member counts, "
            "threshold, confusion matrix, saved metric tables, and source split sizes match."
            if per_class_matches and category_matches
            else "saved per-class/category metrics do not match recomputed values.",
        )
    audit_frame = pd.DataFrame(audit_rows)
    _write_csv(audit_csv_path, audit_frame)
    selected_audit = audit_frame.loc[audit_frame["selected_for_analysis"]]
    failed_selected = selected_audit.loc[selected_audit["status"] != "passed"]
    audit_summary = {
        "selected_runs_passed": int((selected_audit["status"] == "passed").sum()),
        "selected_runs_total": int(len(selected_audit)),
        "excluded_historical_runs": int(
            audit_frame["status"].eq("excluded_historical_run_valid").sum()
        ),
        "excluded_incomplete_runs": int(
            audit_frame["status"].eq("excluded_incomplete_historical_run").sum()
        ),
    }
    _write_json(
        audit_json_path,
        {
            "status": "passed" if not len(failed_selected) else "failed",
            "selected_run_keys": {
                exp: {
                    "experiment": row["experiment"],
                    "run_id": row["run_id"],
                    "seed": int(row["seed"]),
                }
                for exp, row in reference_rows.items()
            },
            "summary": audit_summary,
            "all_completed_runs": audit_rows,
        },
    )
    if len(failed_selected):
        raise RuntimeError("Reconstructed target data failed the artifact audit.")

    fn_frames, fp_frames = [], []
    fn_summary_rows, fp_summary_rows = [], []
    fn_category_rows, fn_confidence_rows, fp_confidence_rows = [], [], []
    fp_member_rows = []
    attack_category_rows, imbalance_rows = [], []
    confusion_rows, feature_error_rows = [], []
    distribution_rows, drift_rows = [], []
    for experiment, run in runs.items():
        fn = _error_records(run, "false_negative")
        fp = _error_records(run, "false_positive")
        fn_frames.append(fn)
        fp_frames.append(fp)
        m = run["metrics"]
        fn_summary_rows.append(
            {
                "experiment": experiment,
                "run_id": run["row"]["run_id"],
                "seed": int(run["row"]["seed"]),
                "total_attack_samples": m["fn"] + m["tp"],
                "detected_attacks": m["tp"],
                "missed_attacks": m["fn"],
                "false_negative_rate": m["fnr"],
                "attack_recall": m["attack_recall"],
                "threshold": run["threshold"],
            }
        )
        fp_summary_rows.append(
            {
                "experiment": experiment,
                "run_id": run["row"]["run_id"],
                "seed": int(run["row"]["seed"]),
                "total_benign_samples": m["tn"] + m["fp"],
                "true_negatives": m["tn"],
                "false_positives": m["fp"],
                "false_positive_rate": m["fpr"],
                "benign_precision": m["benign_precision"],
                "benign_recall": m["benign_recall"],
                "false_discovery_rate": m["false_discovery_rate"],
                "false_positives_per_1000_benign": m["false_positives_per_1000_benign"],
                "threshold": run["threshold"],
            }
        )
        fn_confidence_rows.extend(_confidence_rows(run, fn, "false_negative"))
        fp_confidence_rows.extend(_confidence_rows(run, fp, "false_positive"))
        fn_category_rows.extend(_category_rows(run, run["source"]))
        attack_category_rows.extend(_attack_representation_rows(run))
        imbalance_rows.extend(_class_imbalance_rows(run))
        confusion_rows.extend(_confusion_analysis_rows(run))
        feature_error_rows.extend(_feature_error_rows(run))
        stats, drift = _distribution_rows(
            run, permutation_count=permutation_count, test_sample_size=test_sample_size
        )
        distribution_rows.extend(stats)
        drift_rows.extend(drift)
        target_members = run["target"]["member"].to_numpy(dtype=str)
        fp_mask = (run["actual"] == 0) & (run["predicted"] == 1)
        for member in sorted(np.unique(target_members)):
            member_mask = target_members == member
            benign_member = member_mask & (run["actual"] == 0)
            fp_member = member_mask & fp_mask
            fp_member_rows.append(
                {
                    "experiment": experiment,
                    "run_id": run["row"]["run_id"],
                    "target_member": member,
                    "target_rows": int(member_mask.sum()),
                    "benign_rows": int(benign_member.sum()),
                    "false_positives": int(fp_member.sum()),
                    "false_positive_rate": int(fp_member.sum()) / max(int(benign_member.sum()), 1),
                    "false_positives_per_1000_benign": (
                        1000 * int(fp_member.sum()) / max(int(benign_member.sum()), 1)
                    ),
                }
            )

    drift_frame = pd.DataFrame(drift_rows)
    drift_frame["p_value_adjusted_bh"] = _bh_adjust(
        drift_frame["ks_permutation_pvalue"].astype(float).tolist()
    )
    error_output = {
        "false_negatives.csv": pd.concat(fn_frames, ignore_index=True),
        "false_negative_summary.csv": pd.DataFrame(fn_summary_rows),
        "false_negative_by_category.csv": pd.DataFrame(fn_category_rows),
        "false_negative_confidence.csv": pd.DataFrame(fn_confidence_rows),
        "false_positives.csv": pd.concat(fp_frames, ignore_index=True),
        "false_positive_summary.csv": pd.DataFrame(fp_summary_rows),
        "false_positive_confidence.csv": pd.DataFrame(fp_confidence_rows),
        "false_positive_by_member.csv": pd.DataFrame(fp_member_rows),
        "lowest_recall_attacks.csv": pd.DataFrame(fn_category_rows).sort_values(
            ["experiment", "attack_recall", "total"], ascending=[True, True, False]
        ),
        "attack_category_comparison.csv": pd.DataFrame(fn_category_rows),
        "attack_representation.csv": pd.DataFrame(attack_category_rows),
        "class_imbalance_report.csv": pd.DataFrame(imbalance_rows),
        "confusion_matrix_analysis.csv": pd.DataFrame(confusion_rows),
        "feature_error_comparison.csv": pd.DataFrame(feature_error_rows),
        "feature_distribution_statistics.csv": pd.DataFrame(distribution_rows),
        "feature_drift_scores.csv": drift_frame,
    }
    for filename, frame in error_output.items():
        _write_csv(output_root / filename, frame)

    shap_importance_rows, fn_profile_rows, fp_profile_rows = [], [], []
    for index, (experiment, run) in enumerate(runs.items()):
        model_path = _project_path(run["row"]["model_path"], root)
        importance_rows, local_profiles = _local_shap_profiles(
            run,
            model_path,
            seed=int(run["row"]["seed"]) + index,
            samples_per_error=shap_samples_per_error,
        )
        shap_importance_rows.extend(importance_rows)
        fn_profile_rows.extend(
            row for row in local_profiles if row["error_type"] == "false_negative"
        )
        fp_profile_rows.extend(
            row for row in local_profiles if row["error_type"] == "false_positive"
        )
        _log(
            log_path,
            f"{experiment} saved-model importance and local SHAP analysis completed "
            f"for up to {shap_samples_per_error} examples per error type.",
        )
    feature_importance_frame = pd.DataFrame(shap_importance_rows)
    _write_csv(output_root / "feature_importance.csv", feature_importance_frame)
    _write_csv(
        output_root / "false_negative_feature_profiles.csv",
        pd.DataFrame(fn_profile_rows),
    )
    _write_csv(
        output_root / "false_positive_feature_profiles.csv",
        pd.DataFrame(fp_profile_rows),
    )

    for run in runs.values():
        _save_confusion_plot(
            run,
            plots_dir / f"confusion_matrix_{run['experiment']}.png",
        )
    _save_confusion_comparison(runs, plots_dir / "confusion_matrix_comparison.png")
    _save_feature_distribution_plot(
        runs, plots_dir / "feature_distribution_comparison.png", seed=11
    )
    _save_feature_error_distribution(
        runs, plots_dir / "feature_error_distribution.png", seed=11
    )
    _save_drift_heatmap(drift_frame, plots_dir / "feature_drift_heatmap.png")
    _save_class_distribution_plots(runs, attack_category_rows, plots_dir)

    root_cause_frame = pd.DataFrame(
        _root_cause_rows(runs, drift_frame, pd.DataFrame(imbalance_rows))
    )
    _write_csv(output_root / "root_cause_analysis.csv", root_cause_frame)
    _write_markdown_reports(
        runs,
        audit_summary,
        drift_frame,
        root_cause_frame,
        pd.DataFrame(fn_category_rows),
        pd.DataFrame(fp_member_rows),
        pd.DataFrame(imbalance_rows),
        pd.DataFrame(distribution_rows),
        pd.DataFrame(feature_error_rows),
        feature_importance_frame,
        output_root,
        docs_path,
    )

    input_checksums.update(
        {
            str(audit_csv_path.resolve()): _sha256(audit_csv_path),
            str(audit_json_path.resolve()): _sha256(audit_json_path),
        }
    )
    output_files = sorted(
        str(path.resolve())
        for path in output_root.rglob("*")
        if path.is_file() and path.name not in {"analysis_config.json", "analysis_run.log"}
    )
    config = {
        "status": "completed",
        "analysis": "Phase 2 Step 2 saved-prediction error analysis",
        "started_utc": started_utc,
        "experiments": {
            exp: {
                "run_id": run["row"]["run_id"],
                "seed": int(run["row"]["seed"]),
                "source": run["row"]["source"],
                "target": run["row"]["target"],
                "threshold": run["threshold"],
                "repository_experiment": run["row"]["repository_experiment"],
                "prediction_path": str(_project_path(run["row"]["prediction_path"], root)),
            }
            for exp, run in runs.items()
        },
        "policies": {
            "retraining_performed": False,
            "saved_predictions_used_as_source_of_truth": True,
            "target_labels_used_for_fit_or_threshold_selection": False,
            "target_labels_used_for_posthoc_error_analysis": True,
            "dataset_archives_extracted_or_modified": False,
            "category_taxonomies_merged": False,
            "thresholds_changed": False,
        },
        "parameters": {
            "seed": 11,
            "permutation_count": permutation_count,
            "permutation_test_sample_per_group_max": test_sample_size,
            "shap_samples_per_error_type_max": shap_samples_per_error,
            "shap_background_max": 100,
            "confidence_bands": {
                "low": "< 0.60",
                "medium": "0.60 <= confidence < 0.90",
                "high": ">= 0.90",
            },
            "sample_id": (
                "archive member + zero-based original data-row offset within that member"
            ),
            "feature_set": "saved legacy six-feature mapping",
            "command": (
                "python -B scripts/run_phase2_error_analysis.py "
                f"--experiments {' '.join(experiments)} "
                f"--permutations {permutation_count} "
                f"--test-sample-size {test_sample_size} "
                f"--shap-samples-per-error {shap_samples_per_error}"
            ),
        },
        "artifact_audit": audit_summary,
        "archive_provenance": archive_provenance,
        "input_sha256": input_checksums,
        "outputs": output_files + [str(docs_path.resolve())],
        "elapsed_seconds": time.perf_counter() - started,
    }
    _write_json(metadata_dir / "analysis_config.json", config)
    _log(log_path, f"Analysis completed in {config['elapsed_seconds']:.2f} seconds.")
    return config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze saved Phase 2 E1/E2 predictions without retraining."
    )
    parser.add_argument("--experiments", nargs="+", choices=("E1", "E2"), default=["E1", "E2"])
    parser.add_argument("--permutations", type=int, default=499)
    parser.add_argument("--test-sample-size", type=int, default=2000)
    parser.add_argument("--shap-samples-per-error", type=int, default=50)
    parser.add_argument("--output-root", default="results/phase2/error_analysis")
    parser.add_argument("--report", default="docs/phase2_error_analysis.md")
    args = parser.parse_args()
    if args.permutations < 1 or args.test_sample_size < 2 or args.shap_samples_per_error < 1:
        parser.error("permutations and SHAP samples must be positive; test sample size >= 2.")

    output_root = _project_path(args.output_root)
    report_path = _project_path(args.report)
    metadata_dir = output_root / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    config_path = metadata_dir / "analysis_config.json"
    try:
        config = run_analysis(
            args.experiments,
            args.permutations,
            args.test_sample_size,
            args.shap_samples_per_error,
            output_root,
            report_path,
        )
    except Exception as exc:
        log_path = metadata_dir / "analysis_run.log"
        _log(log_path, f"FAILED: {type(exc).__name__}: {exc}")
        _log(log_path, traceback.format_exc())
        _write_json(
            config_path,
            {
                "status": "failed",
                "analysis": "Phase 2 Step 2 saved-prediction error analysis",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            },
        )
        raise
    print(
        f"Completed error analysis for {', '.join(config['experiments'])}; "
        f"outputs: {output_root}"
    )


if __name__ == "__main__":
    main()

"""Compare CIC Random Forest class weights before one frozen UNSW evaluation."""

import hashlib
import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_pair import analyze_thresholds, load_harmonised_data
from src.data.feature_mapping import load_mapping
from src.evaluation.metrics import classification_metrics
from src.models.calibration import ProbCalibrator
from src.utils.io import load_yaml
from src.utils.leakage import DataSplit


ROOT = Path(__file__).resolve().parent.parent
BASELINE_DIR = ROOT / "experiments" / "E1_baseline_v2"
FEATURE_BASELINE_DIR = ROOT / "experiments" / "E1-FE2"
OUTPUT_DIR = ROOT / "experiments" / "E1-CW"
MAX_VALIDATION_FPR = 0.05
SEED = 11


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _lock_or_verify_snapshot(directory: Path) -> None:
    """Create a checksum manifest once, then fail if a frozen snapshot changes."""
    manifest_path = directory / "SHA256SUMS.json"
    current = {
        str(path.relative_to(directory)): _sha256(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path != manifest_path
    }
    if manifest_path.exists():
        expected = json.loads(manifest_path.read_text(encoding="utf-8"))
        if current != expected:
            changed = sorted(
                name
                for name in set(current) | set(expected)
                if current.get(name) != expected.get(name)
            )
            raise RuntimeError(
                f"Frozen experiment snapshot changed ({directory}): {changed}"
            )
        return
    manifest_path.write_text(json.dumps(current, indent=2), encoding="utf-8")


def _select_operating_point(
    y_true: np.ndarray, probabilities: np.ndarray, class_weight: str
) -> tuple[dict, pd.DataFrame]:
    threshold_table = analyze_thresholds(y_true, probabilities)
    threshold_table["class_weight"] = class_weight
    eligible = threshold_table.loc[
        threshold_table["fpr"] <= MAX_VALIDATION_FPR
    ].copy()
    if eligible.empty:
        raise RuntimeError(
            f"No source-validation threshold meets FPR <= {MAX_VALIDATION_FPR:.1%} "
            f"for class_weight={class_weight}."
        )
    eligible["threshold_distance"] = (eligible["threshold"] - 0.5).abs()
    best = eligible.sort_values(
        ["macro_f1", "threshold_distance", "threshold"],
        ascending=[False, True, True],
        kind="stable",
    ).iloc[0]
    return best.to_dict(), threshold_table


def main() -> None:
    if OUTPUT_DIR.exists() and (OUTPUT_DIR / "metrics.json").exists():
        raise FileExistsError(
            f"Class-weight experiment already exists; refusing to overwrite: {OUTPUT_DIR}"
        )
    for snapshot in (BASELINE_DIR, FEATURE_BASELINE_DIR):
        if not snapshot.is_dir():
            raise FileNotFoundError(f"Required frozen snapshot not found: {snapshot}")
        _lock_or_verify_snapshot(snapshot)

    details = json.loads(
        (FEATURE_BASELINE_DIR / "run_details.json").read_text(encoding="utf-8")
    )
    if details["seed"] != SEED or details["feature_set"] != "extended":
        raise ValueError("E1-FE2 snapshot does not match the required seed and feature set.")
    if details["random_forest_parameters"]["class_weight"] != "balanced":
        raise ValueError("E1-FE2 baseline must use class_weight='balanced'.")

    exp_cfg = load_yaml(ROOT / "configs" / "experiment_config.yaml")
    run_cfg = dict(exp_cfg)
    run_cfg["test_size_within"] = 0.0
    run_cfg["risk"] = {**exp_cfg.get("risk", {}), "shift_validation": False}
    ds_cfg = load_yaml(ROOT / "configs" / "dataset_config.yaml")
    mapping = load_mapping(str(ROOT / "configs" / "feature_mapping.yaml"))

    cic_x, cic_y, _ = load_harmonised_data(
        ["cic"],
        run_cfg,
        ds_cfg,
        mapping,
        seed=SEED,
        feature_set="extended",
    )["cic"]

    model_features = list(details["features"])
    if list(cic_x.columns) != model_features:
        raise ValueError(
            "CIC feature frame differs from the frozen E1-FE2 model feature order."
        )
    train_idx = np.load(FEATURE_BASELINE_DIR / "cic_s11_split_train_idx.npy")
    val_idx = np.load(FEATURE_BASELINE_DIR / "cic_s11_split_val_idx.npy")
    if len(train_idx) + len(val_idx) != len(cic_x):
        raise ValueError("Frozen CIC train/validation indices do not cover the sample.")
    if np.intersect1d(train_idx, val_idx).size:
        raise ValueError("Frozen CIC train and validation indices overlap.")

    preprocessor = joblib.load(FEATURE_BASELINE_DIR / "preprocessor.joblib")
    if list(preprocessor.feature_names_in_) != model_features:
        raise ValueError("Frozen preprocessor feature order differs from run metadata.")
    model_params = details["random_forest_parameters"].copy()
    model_params["random_state"] = SEED
    X_train_raw = cic_x.iloc[train_idx].reset_index(drop=True)
    X_val_raw = cic_x.iloc[val_idx].reset_index(drop=True)
    y_train = np.asarray(cic_y)[train_idx]
    y_val = np.asarray(cic_y)[val_idx]
    X_train = np.asarray(preprocessor.transform(X_train_raw), dtype=np.float32)
    X_val = np.asarray(preprocessor.transform(X_val_raw), dtype=np.float32)
    source_val = DataSplit(
        "cic_source_val",
        "source_val",
        X_val,
        y_val,
        X_val_raw,
    )

    calibration_method = exp_cfg.get("calibration", {}).get("method", "isotonic")
    candidate_models = {
        "balanced": joblib.load(FEATURE_BASELINE_DIR / "model.joblib"),
    }
    if candidate_models["balanced"].get_params()["class_weight"] != "balanced":
        raise ValueError("Frozen balanced candidate has unexpected class weights.")

    subsample_params = {**model_params, "class_weight": "balanced_subsample"}
    subsample_model = RandomForestClassifier(**subsample_params)
    subsample_model.fit(X_train, y_train)
    candidate_models["balanced_subsample"] = subsample_model

    validation_rows = []
    threshold_frames = []
    operating_points = {}
    calibrators = {}
    for class_weight, model in candidate_models.items():
        raw_probabilities = model.predict_proba(X_val)[:, 1]
        calibrator = ProbCalibrator(method=calibration_method).fit(
            raw_probabilities, y_val, source_val, legacy=True
        )
        probabilities = calibrator.predict(raw_probabilities)
        operating_point, threshold_table = _select_operating_point(
            y_val, probabilities, class_weight
        )
        calibrators[class_weight] = calibrator
        operating_points[class_weight] = operating_point
        threshold_frames.append(threshold_table)
        validation_rows.append(
            {
                "class_weight": class_weight,
                "selected_threshold": float(operating_point["threshold"]),
                "validation_macro_f1": float(operating_point["macro_f1"]),
                "validation_attack_recall": float(operating_point["attack_recall"]),
                "validation_attack_precision": float(
                    operating_point["attack_precision"]
                ),
                "validation_fpr": float(operating_point["fpr"]),
                "validation_balanced_accuracy": float(
                    operating_point["balanced_accuracy"]
                ),
                "validation_accuracy": float(operating_point["accuracy"]),
                "validation_tn": int(operating_point["tn"]),
                "validation_fp": int(operating_point["fp"]),
                "validation_fn": int(operating_point["fn"]),
                "validation_tp": int(operating_point["tp"]),
            }
        )

    validation_summary = pd.DataFrame(validation_rows)
    validation_summary["tie_preference"] = validation_summary["class_weight"].map(
        {"balanced": 0, "balanced_subsample": 1}
    )
    selected_row = validation_summary.sort_values(
        ["validation_macro_f1", "validation_fpr", "tie_preference"],
        ascending=[False, True, True],
        kind="stable",
    ).iloc[0]
    selected_weight = str(selected_row["class_weight"])
    selected_model = candidate_models[selected_weight]
    selected_calibrator = calibrators[selected_weight]
    selected_threshold = float(operating_points[selected_weight]["threshold"])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    selected_model_path = OUTPUT_DIR / "model.joblib"
    preprocessor_path = OUTPUT_DIR / "preprocessor.joblib"
    calibrator_path = OUTPUT_DIR / "calibrator.joblib"
    joblib.dump(selected_model, selected_model_path)
    shutil.copy2(FEATURE_BASELINE_DIR / "preprocessor.joblib", preprocessor_path)
    joblib.dump(selected_calibrator, calibrator_path)
    shutil.copy2(
        FEATURE_BASELINE_DIR / "cic_s11_split_train_idx.npy",
        OUTPUT_DIR / "cic_s11_split_train_idx.npy",
    )
    shutil.copy2(
        FEATURE_BASELINE_DIR / "cic_s11_split_val_idx.npy",
        OUTPUT_DIR / "cic_s11_split_val_idx.npy",
    )
    validation_summary.drop(columns=["tie_preference"]).to_csv(
        OUTPUT_DIR / "validation_class_weights.csv", index=False
    )
    pd.concat(threshold_frames, ignore_index=True).to_csv(
        OUTPUT_DIR / "validation_thresholds.csv", index=False
    )
    pd.DataFrame(validation_rows).to_csv(
        ROOT / "results" / "tables" / "class_weight_comparison_seed11.csv",
        index=False,
    )
    pd.concat(threshold_frames, ignore_index=True).to_csv(
        ROOT / "results" / "tables" / "class_weight_thresholds_seed11.csv",
        index=False,
    )
    threshold_config = {
        "value": selected_threshold,
        "selection": "maximum CIC validation Macro-F1 subject to validation FPR <= 0.05",
        "max_validation_fpr": MAX_VALIDATION_FPR,
        "selected_class_weight": selected_weight,
        "validation_metrics": operating_points[selected_weight],
    }
    (OUTPUT_DIR / "threshold.json").write_text(
        json.dumps(threshold_config, indent=2, default=str), encoding="utf-8"
    )
    config = {
        "experiment": "E1-CW",
        "feature_set": "extended",
        "seed": SEED,
        "max_validation_fpr": MAX_VALIDATION_FPR,
        "candidate_class_weights": ["balanced", "balanced_subsample"],
        "selected_class_weight": selected_weight,
        "dataset_config": ds_cfg,
        "experiment_config": exp_cfg,
        "feature_mapping": mapping,
        "model_config": load_yaml(ROOT / "configs" / "model_config.yaml"),
        "selected_model_parameters": selected_model.get_params(),
    }
    (OUTPUT_DIR / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    (OUTPUT_DIR / "run_details.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "source_train_rows": int(len(train_idx)),
                "source_validation_rows": int(len(val_idx)),
                "features": model_features,
                "selected_class_weight": selected_weight,
                "selected_model_parameters": selected_model.get_params(),
                "target_labels_used_for_selection": False,
                "archive_extracted": False,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    for filename in (
        "cic_sampling_seed11.csv",
        "cic_attack_categories_seed11.csv",
    ):
        report = ROOT / "results" / "reports" / filename
        if report.is_file():
            shutil.copy2(report, OUTPUT_DIR / filename)

    unsw_x, unsw_y, _ = load_harmonised_data(
        ["unsw"],
        run_cfg,
        ds_cfg,
        mapping,
        seed=SEED,
        feature_set="extended",
    )["unsw"]
    missing_features = sorted(set(model_features) - set(unsw_x.columns))
    if missing_features:
        raise ValueError(f"UNSW feature frame lacks model inputs: {missing_features}")
    X_target = np.asarray(
        preprocessor.transform(unsw_x[model_features]), dtype=np.float32
    )
    target_probabilities = selected_calibrator.predict(
        selected_model.predict_proba(X_target)[:, 1]
    )
    target_predictions = (target_probabilities >= selected_threshold).astype(int)
    target_metrics = classification_metrics(
        unsw_y, target_probabilities, thr=selected_threshold
    )
    cm = confusion_matrix(unsw_y, target_predictions, labels=[0, 1])
    pd.DataFrame(
        {
            "actual_label": unsw_y,
            "attack_probability": target_probabilities,
            "predicted_label": target_predictions,
        }
    ).to_csv(OUTPUT_DIR / "predictions.csv", index=False)
    pd.DataFrame(
        cm,
        index=["Actual Normal", "Actual Attack"],
        columns=["Predicted Normal", "Predicted Attack"],
    ).to_csv(OUTPUT_DIR / "confusion_matrix.csv")
    result = {
        "experiment": "E1-CW",
        "source": "CIC-IDS2017",
        "target": "UNSW-NB15 official testing-set CSV",
        "selected_class_weight": selected_weight,
        "selected_threshold": selected_threshold,
        "validation_selection": operating_points[selected_weight],
        "validation_candidates": validation_rows,
        "target_metrics": target_metrics,
        "target_confusion_matrix": cm.tolist(),
        "target_rows": int(len(unsw_y)),
        "target_labels_used_for_selection": False,
        "archive_extracted": False,
    }
    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8"
    )

    _lock_or_verify_snapshot(OUTPUT_DIR)
    for snapshot in (BASELINE_DIR, FEATURE_BASELINE_DIR):
        _lock_or_verify_snapshot(snapshot)
    print(
        f"Selected class_weight={selected_weight} by CIC validation "
        f"(Macro-F1={selected_row['validation_macro_f1']:.4f}, "
        f"FPR={selected_row['validation_fpr']:.4f}); "
        f"UNSW Macro-F1={target_metrics['macro_f1']:.4f}, "
        f"attack recall={target_metrics['attack_recall']:.4f}, "
        f"FPR={target_metrics['fpr']:.4f}."
    )
    print(f"Frozen class-weight experiment saved at {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

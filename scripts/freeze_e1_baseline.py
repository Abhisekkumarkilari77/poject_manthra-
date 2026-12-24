"""Freeze the current E1 model and create target-side diagnostics without extraction."""

import html
import argparse
import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_pair import load_harmonised_data
from src.utils.io import load_yaml


ROOT = Path(__file__).resolve().parent.parent
SOURCE_BUNDLE = ROOT / "models" / "cic_s11"
CONFIG_FILES = (
    "dataset_config.yaml",
    "experiment_config.yaml",
    "feature_mapping.yaml",
    "model_config.yaml",
)


def _write_probability_report(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    output: Path,
    experiment: str,
) -> None:
    bins = np.linspace(0.0, 1.0, 41)
    class_histograms = []
    summary = []
    for label, name in ((0, "Normal"), (1, "Attack")):
        values = probabilities[labels == label]
        counts, _ = np.histogram(values, bins=bins)
        density = counts / max(int(counts.sum()), 1)
        class_histograms.append((name, density))
        summary.append(
            {
                "class": name,
                "count": int(len(values)),
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "min": float(np.min(values)),
                "q25": float(np.quantile(values, 0.25)),
                "median": float(np.median(values)),
                "q75": float(np.quantile(values, 0.75)),
                "max": float(np.max(values)),
            }
        )

    chart_width, chart_height = 800, 260
    max_density = max(float(hist.max()) for _, hist in class_histograms) or 1.0
    bar_width = chart_width / (len(bins) - 1)
    bars = []
    colors = {"Normal": "#3274a1", "Attack": "#d9534f"}
    for class_index, (name, density) in enumerate(class_histograms):
        for index, value in enumerate(density):
            height = float(value) / max_density * (chart_height - 25)
            x = 50 + index * bar_width + class_index * bar_width / 2
            bars.append(
                f'<rect x="{x:.2f}" y="{chart_height - height:.2f}" '
                f'width="{bar_width / 2:.2f}" height="{height:.2f}" '
                f'fill="{colors[name]}" fill-opacity="0.8"/>'
            )
    table_rows = "".join(
        "<tr>"
        + "".join(
            f"<td>{html.escape(str(value)) if isinstance(value, str) else f'{value:.6g}'}</td>"
            for value in item.values()
        )
        + "</tr>"
        for item in summary
    )
    svg = (
        f'<svg viewBox="0 0 {chart_width + 100} {chart_height + 50}" '
        'role="img" aria-label="Attack probability histogram">'
        f'<line x1="50" y1="{chart_height}" x2="{chart_width + 50}" '
        f'y2="{chart_height}" stroke="#333"/>'
        + "".join(bars)
        + f'<text x="50" y="{chart_height + 25}">0</text>'
        + f'<text x="{chart_width + 40}" y="{chart_height + 25}">1</text>'
        + '<text x="400" y="20" text-anchor="middle">Attack probability</text>'
        + "</svg>"
    )
    output.write_text(
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>{html.escape(experiment)} probability diagnostics</title>"
        "<style>body{font:15px sans-serif;max-width:1000px;margin:2rem auto}"
        "table{border-collapse:collapse}td,th{border:1px solid #bbb;padding:.4rem}"
        "svg{width:100%;height:auto}.legend span{margin-right:1rem}</style></head>"
        f"<body><h1>{html.escape(experiment)} probability diagnostics</h1>"
        f"<p>Target rows: {len(labels):,}; CIC-validation threshold: {threshold:.4f}</p>"
        "<p class='legend'><span style='color:#3274a1'>Normal</span>"
        "<span style='color:#d9534f'>Attack</span></p>"
        f"{svg}<h2>Probability distribution by actual label</h2>"
        "<table><thead><tr>"
        + "".join(f"<th>{html.escape(key)}</th>" for key in summary[0])
        + "</tr></thead><tbody>"
        + table_rows
        + "</tbody></table></body></html>",
        encoding="utf-8",
    )
    pd.DataFrame(summary).to_csv(output.with_name("probability_summary.csv"), index=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze a completed E1 run and create target-side diagnostics."
    )
    parser.add_argument("--experiment", choices=["E1", "E1-FE2"], default="E1")
    parser.add_argument("--feature-set", choices=["legacy", "extended"])
    args = parser.parse_args()
    feature_set = args.feature_set or (
        "extended" if args.experiment == "E1-FE2" else "legacy"
    )
    if args.experiment == "E1-FE2" and feature_set != "extended":
        parser.error("E1-FE2 requires --feature-set extended.")
    out_name = "E1_baseline_v2" if args.experiment == "E1" else args.experiment
    out_dir = ROOT / "experiments" / out_name

    if not SOURCE_BUNDLE.is_dir():
        raise FileNotFoundError(f"Existing E1 model bundle not found: {SOURCE_BUNDLE}")
    if out_dir.exists() and (out_dir / "run_details.json").exists():
        raise FileExistsError(
            f"Experiment snapshot already exists and will not be overwritten: {out_dir}"
        )

    result_path = ROOT / "results" / "tables" / "main_results.csv"
    results = pd.read_csv(result_path)
    baseline_rows = results.loc[
        (results["experiment"] == args.experiment) & (results["seed"] == 11)
    ]
    if len(baseline_rows) != 1:
        raise ValueError(
            f"Expected exactly one {args.experiment} seed-11 row in main_results.csv."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    for source_name, target_name in (
        ("rf.joblib", "model.joblib"),
        ("preprocessor.joblib", "preprocessor.joblib"),
        ("calibrator.joblib", "calibrator.joblib"),
        ("domain_ref.joblib", "domain_ref.joblib"),
        ("risk_config.json", "risk_config.json"),
        ("metadata.json", "metadata.json"),
    ):
        shutil.copy2(SOURCE_BUNDLE / source_name, out_dir / target_name)

    config = {
        name.removesuffix(".yaml"): load_yaml(ROOT / "configs" / name)
        for name in CONFIG_FILES
    }
    config["feature_set"] = feature_set
    config["experiment"] = args.experiment
    with (out_dir / "config.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False)

    model = joblib.load(out_dir / "model.joblib")
    preprocessor = joblib.load(out_dir / "preprocessor.joblib")
    calibrator = joblib.load(out_dir / "calibrator.joblib")
    model_features = list(preprocessor.feature_names_in_)
    if feature_set == "legacy" and any(
        name in model_features
        for name in (
            "packet_asymmetry",
            "forward_packet_ratio",
            "backward_packet_ratio",
            "log_duration",
            "log_total_packets",
        )
    ):
        raise ValueError("The saved model is not a legacy-feature E1 model.")
    if feature_set == "extended" and not {
        "packet_asymmetry",
        "forward_packet_ratio",
        "backward_packet_ratio",
        "log_duration",
        "log_total_packets",
    }.issubset(model_features):
        raise ValueError("The saved model is missing the E1-FE2 derived features.")
    risk_config = json.loads((out_dir / "risk_config.json").read_text(encoding="utf-8"))
    experiment_config = config["experiment_config"]
    run_config = dict(experiment_config)
    run_config["test_size_within"] = 0.0
    run_config["risk"] = {
        **experiment_config.get("risk", {}),
        "shift_validation": False,
    }
    dataset_config = config["dataset_config"]
    feature_mapping = config["feature_mapping"]
    X_target, y_target, _ = load_harmonised_data(
        ["unsw"],
        run_config,
        dataset_config,
        feature_mapping,
        seed=11,
        feature_set=feature_set,
    )["unsw"]
    missing_features = sorted(set(model_features) - set(X_target.columns))
    if missing_features:
        raise ValueError(f"Target feature frame lacks model inputs: {missing_features}")
    X_transformed = preprocessor.transform(X_target)
    raw_probabilities = model.predict_proba(X_transformed)[:, 1]
    probabilities = calibrator.predict(raw_probabilities)
    predictions = (probabilities >= risk_config["threshold"]).astype(np.int64)
    if len(predictions) != len(y_target):
        raise ValueError("Prediction and target-label row counts differ.")

    pd.DataFrame(
        {
            "actual_label": y_target,
            "attack_probability": probabilities,
            "predicted_label": predictions,
        }
    ).to_csv(out_dir / "predictions.csv", index=False)
    cm = confusion_matrix(y_target, predictions, labels=[0, 1])
    pd.DataFrame(
        cm,
        index=["Actual Normal", "Actual Attack"],
        columns=["Predicted Normal", "Predicted Attack"],
    ).to_csv(out_dir / "confusion_matrix.csv")
    report = classification_report(
        y_target,
        predictions,
        labels=[0, 1],
        target_names=["Normal", "Attack"],
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(baseline_rows.iloc[0].to_dict(), index=[0]).to_csv(
        out_dir / "metrics.csv", index=False
    )
    (out_dir / "metrics.json").write_text(
        json.dumps(
            {
                "reported_metrics": baseline_rows.iloc[0].to_dict(),
                "classification_report": report,
                "confusion_matrix": cm.tolist(),
                "target_rows": int(len(y_target)),
                "feature_names": model_features,
                "harmonized_target_columns": list(X_target.columns),
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    (out_dir / "threshold.json").write_text(
        json.dumps(
            {
                "value": float(risk_config["threshold"]),
                "selection": "maximum Macro-F1 on CIC source validation",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _write_probability_report(
        np.asarray(y_target), probabilities, risk_config["threshold"],
        out_dir / "probability_diagnostics.html", args.experiment,
    )

    source_split = ROOT / "results" / "processed"
    train_idx = np.load(source_split / "cic_s11_split_train_idx.npy")
    val_idx = np.load(source_split / "cic_s11_split_val_idx.npy")
    for filename in (
        "cic_s11_split_train_idx.npy",
        "cic_s11_split_val_idx.npy",
        "cic_sampling_seed11.csv",
        "cic_attack_categories_seed11.csv",
    ):
        source_file = (
            source_split / filename
            if filename.endswith(".npy")
            else ROOT / "results" / "reports" / filename
        )
        if source_file.is_file():
            shutil.copy2(source_file, out_dir / filename)
    (out_dir / "run_details.json").write_text(
        json.dumps(
            {
                "source": "CIC-IDS2017",
                "target": "UNSW-NB15 official testing-set CSV",
                "seed": 11,
                "source_train_rows": int(len(train_idx)),
                "source_validation_rows": int(len(val_idx)),
                "target_test_rows": int(len(y_target)),
                "experiment": args.experiment,
                "feature_set": feature_set,
                "features": model_features,
                "harmonized_target_columns": list(X_target.columns),
                "random_forest_parameters": model.get_params(),
                "archive_extracted": False,
                "target_labels_used_for_selection": False,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print(f"Frozen {args.experiment} at {out_dir}")
    print(f"Confusion matrix [Normal, Attack]: {cm.tolist()}")
    print(f"Probability diagnostics: {out_dir / 'probability_diagnostics.html'}")


if __name__ == "__main__":
    main()

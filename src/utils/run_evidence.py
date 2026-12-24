"""Versioned run records. Shared CSVs and plots are rebuildable release views."""

import json
import shutil
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.utils.experiment_manifest import (
    json_value, register_output, save_manifest, update_status, verify_outputs,
)


def configured_forest(config, seed):
    required = {"n_estimators", "max_depth", "min_samples_leaf",
                "max_features", "class_weight", "n_jobs"}
    baselines = config.get("baselines") if isinstance(config, dict) else None
    params = baselines.get("random_forest") if isinstance(baselines, dict) else None
    if not isinstance(params, dict) or required - params.keys():
        missing = required - params.keys() if isinstance(params, dict) else required
        raise ValueError(f"Missing baselines.random_forest parameters: {sorted(missing)}")
    if "random_state" in params and params["random_state"] != seed:
        raise ValueError("RF random_state conflicts with the requested seed")
    return RandomForestClassifier(**{**params, "random_state": seed})


def verify_forest(model, config, seed, path):
    recorded = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = configured_forest(config, seed).get_params()
    if model.get_params() != expected or recorded.get("model_parameters") != json_value(expected):
        raise ValueError("RF parameters disagree with YAML or run.json")


def _check_timing_tables(summary, flows):
    """Require a complete paired measurement, independent of the H6 outcome."""
    strategies = {"always_on", "event_triggered", "risk_triggered"}
    if len(summary) != len(strategies) or {row["strategy"] for row in summary} != strategies:
        raise ValueError("Missing or duplicated timing strategy")
    if {row["explanation_method"] for row in flows} != strategies:
        raise ValueError("Missing timing records")
    reference = None
    for row in summary:
        subset = [r for r in flows if r["explanation_method"] == row["strategy"]]
        ids = {r["sample_id"]: r["inspected"] for r in subset}
        if len(ids) != len(subset) or len(ids) != row["n_flows"]:
            raise ValueError("Missing or duplicated timing samples")
        if reference is not None and reference != ids:
            raise ValueError("Mismatched strategy cohorts")
        reference = ids
        captured = sum(r["inspected"] and r["explained"] for r in subset)
        if row["n_flagged"] != sum(ids.values()) or row["n_flagged_explained"] != captured:
            raise ValueError("Inconsistent timing capture counts")
        if any(r["explanation_requested"] != r["explained"] for r in subset):
            raise ValueError("A requested explanation failed")


def freeze_tables(manifest, run_dir, result, gaps):
    """Persist original rows before aggregate joins can change types or membership."""
    tables = {"main_results": [result["main_row"]]}
    if "within_row" in result:
        tables["within_results"] = [result["within_row"]]
    for key in ("feature_compatibility", "domain_shift_report"):
        if key in result:
            tables[key] = result[key]
    if 2 in gaps:
        tables["ablation_results"] = result["ablation_rows"]
        tables["risk_evidence"] = result["risk_rows"]
    if 3 in gaps:
        tables["selective_results"] = result["selective_rows"]
    if gaps & {4, 5}:
        tables["attack_results"] = result["attack_rows"]
        tables["attack_flow_results"] = result["attack_flow_rows"]
        tables["robustness_quality"] = result["robustness_quality_rows"]
    if 5 in gaps or (6 in gaps and result.get("xai_rel_rows")):
        tables["shap_reliability"] = result["xai_rel_rows"]
        tables["shap_pairs"] = result["xai_pair_rows"]
    if 6 in gaps:
        tables["xai_latency"] = result["xai_lat_rows"]
        tables["xai_latency_flows"] = result["xai_latency_flow_rows"]
    if 6 in gaps:
        _check_timing_tables(tables["xai_latency"], tables["xai_latency_flows"])
    directory = run_dir / "tables"
    directory.mkdir()
    for name, records in tables.items():
        if not records:
            raise ValueError(f"Missing requested run table: {name}")
        for row in records:
            expected = ("WITHIN_" if name == "within_results" else "") + manifest["experiment"]
            if (row["experiment"], row["seed"]) != (expected, manifest["seed"]):
                raise ValueError(f"Unexpected cohort in {name}")
            row["run_id"] = manifest["run_id"]
        path = directory / f"{name}.csv"
        pd.DataFrame(records).to_csv(path, mode="x", index=False)
        register_output(manifest, name, path, run_dir=run_dir)


def freeze_output(manifest, run_dir, key, path):
    """Copy derived evidence once. Separate all-seed reports from run slices."""
    if key in manifest["output_hashes"]:
        # The original in-memory slice was already frozen before merging.
        return
    if not path.is_file():
        raise FileNotFoundError(path)
    directory = run_dir / "release"
    if path.suffix == ".csv":
        frame = pd.read_csv(path)
        if {"experiment", "seed"} <= set(frame):
            frame = frame.loc[(frame.experiment == manifest["experiment"])
                              & (frame.seed == manifest["seed"])]
            if key == "shap_missing" and not frame.empty:
                raise ValueError("Requested SHAP conditions incomplete")
            if frame.empty and key != "shap_missing":
                raise ValueError(f"No run rows for {key}")
            directory = run_dir / "tables"
        directory.mkdir(exist_ok=True)
        dest = directory / path.name
        frame.to_csv(dest, mode="x", index=False)
    else:
        if path.suffix == ".json":
            directory = run_dir / "records"
        directory.mkdir(exist_ok=True)
        dest = directory / path.name
        with path.open("rb") as source, dest.open("xb") as target:
            shutil.copyfileobj(source, target)
    register_output(manifest, key, dest, run_dir=run_dir)


def complete_run(manifest, project, required):
    """The only transition to completed occurs after every requested stage passed."""
    missing = set(required) - manifest["output_hashes"].keys()
    if missing:
        raise ValueError(f"Missing requested outputs: {sorted(missing)}")
    manifest["required_outputs"] = sorted(required)
    errors = verify_outputs(manifest, project)
    if errors:
        raise ValueError("; ".join(errors))
    completed = update_status(dict(manifest), "completed")
    save_manifest(completed)
    manifest.update(completed)

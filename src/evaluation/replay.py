"""Replay sealed local model bundles without fitting or changing release files."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.defense.constraints import ConstraintValidator
from src.defense.uncertainty import uncertainty
from src.evaluation.cohort_evidence import sample_digest
from src.qacs import QACSConfig, QACSIDS
from src.utils.experiment_manifest import canonical_digest, verify_outputs
from src.utils.io import load_yaml
from src.utils.leakage import DataSplit, FrozenPipeline
from src.utils.run_evidence import verify_forest


def sealed_runs(root=Path(".")):
    manifests = {}
    for file in (root / "results/manifests").glob("*.json"):
        m = json.loads(file.read_text(encoding="utf-8"))
        if m.get("data_mode") != "real" or m.get("status") != "completed":
            continue
        key = (m["experiment"], m["seed"])
        if key not in manifests or manifests[key]["created_at"] < m["created_at"]:
            manifests[key] = m
    return manifests


def load_bundle(m, root=Path(".")):
    if m.get("schema_version") != 2 or m["status"] != "completed" or m["data_mode"] != "real":
        raise ValueError("Expected a completed schema 2 real-data run")
    errors = verify_outputs(m, root)
    if errors:
        raise ValueError("; ".join(errors))
    run = root / m["run_directory"]
    files = {name: run / path for name, path in m["output_paths"].items()}
    cfg = m["run_config"]
    if load_yaml(root / "configs/constraints.yaml") != cfg["constraints"]:
        raise ValueError("Constraints changed since the original run")
    rf = joblib.load(files["model_rf"])
    verify_forest(rf, cfg["model_config"], m["seed"], files["run_metadata"])
    if len(rf.estimators_) != 200:
        raise ValueError("Expected a fitted 200-tree forest")
    system = QACSIDS(
        FrozenPipeline(joblib.load(files["model_preprocessor"])).freeze(), rf,
        joblib.load(files["model_calibrator"]), uncertainty, joblib.load(files["model_domain"]),
        ConstraintValidator(str(root / "configs/constraints.yaml")), QACSConfig(**cfg["policy"]),
    )
    with np.load(files["evaluation_inputs"], allow_pickle=False) as inputs:
        names = inputs["columns"].tolist()
        if names != cfg["feature_order"] or len(names) != 6:
            raise ValueError("Changed feature order or count")
        source = pd.DataFrame(inputs["source"], columns=names)
        target = pd.DataFrame(inputs["target"], columns=names)
        ys, yt = inputs["source_labels"], inputs["target_labels"]
    main = pd.read_csv(files["main_results"]).iloc[0]
    if sample_digest(target, yt) != main.target_cohort_sha256:
        raise ValueError("Wrong evaluation sample")

    def partition(name, role):
        idx = np.load(files["partition_" + name], allow_pickle=False)
        raw = source.iloc[idx].reset_index(drop=True)
        return DataSplit(name, role, system.pre.transform(raw), ys[idx], raw)

    lineage = {k: main[k] for k in ("model_hash", "feature_mapping_hash", "run_id",
                                    "data_mode", "source_cohort_sha256", "target_cohort_sha256")}
    bundle = {"system": system, "lineage": lineage,
              "s_train": partition("train", "source_train"),
              "s_val": partition("selection", "source_val"),
              "s_fval": partition("final_validation", "source_final_validation")}
    test = DataSplit(m["target"], "target_test", system.pre.transform(target), yt, target)
    return bundle, test


# Only these reporting artifacts may be supplied by an explanation replay.
EXPLANATION_OUTPUTS = {
    "shap_reliability": "tables/shap_reliability.csv",
    "shap_pairs": "tables/shap_pair_manifest.csv",
    "shap_pair_counts": "tables/shap_pair_counts.csv",
    "shap_missing": "tables/shap_missing_conditions.csv",
    "shap_summary": "tables/shap_reliability_summary.csv",
    "shap_plot": "graphs/shap_reliability.png",
    "xai_latency": "tables/xai_latency.csv",
    "xai_latency_flows": "tables/xai_latency_flows.csv",
    "xai_latency_summary": "tables/xai_latency_summary.csv",
    "xai_capture": "tables/xai_capture.csv",
    "xai_latency_plot": "graphs/xai_latency.png",
}


def explanation_hashes(results, parent):
    """Resolve a separately sealed explanation release linked to the exact model run."""
    files = (results / "runs/explanations/releases").glob("*/release.json")
    for file in sorted(files, key=lambda x: x.stat().st_mtime_ns, reverse=True):
        record = json.loads(file.read_text(encoding="utf-8"))
        if record["parents"].get(parent["run_id"]) != canonical_digest(parent):
            continue
        hashes = {}
        for key, name in EXPLANATION_OUTPUTS.items():
            with (file.parent / Path(name).name).open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if record["output_hashes"].get(key) != actual:
                raise ValueError(f"Changed explanation release artifact {key}")
            hashes[key] = actual
        return hashes
    return {}

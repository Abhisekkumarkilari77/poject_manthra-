"""Experiment manifest: unique run IDs, status lifecycle, and output hash registry.

Status lifecycle: pending -> running -> completed -> validated
An interrupted run stays 'incomplete', never becomes 'completed'.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
try:
    import torch
except ImportError:
    torch = None
from src.utils.io import git_commit_hash

MANIFEST_ROOT = Path("results/manifests")


def _pkg_versions() -> dict:
    versions = {
        "torch": None,
        "shap": None,
    }
    for package in versions:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    return {
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        **versions,
    }


def _hash_file(path: Path) -> str:
    if not path.exists():
        return "missing"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(1 << 20)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def json_value(value):
    """Snapshot configuration values as strict JSON, including absent CSV metadata."""
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def canonical_digest(payload):
    encoded = json.dumps(json_value(payload), sort_keys=True, allow_nan=False,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def create_manifest(
    experiment: str,
    seed: int,
    source: str,
    target: str,
    model_hash: str,
    feature_hash: str,
    archive_hashes: dict,
    attack_config: dict,
    xai_config: dict,
    risk_config: dict,
    source_split_manifest: dict | None = None,
    run_config: dict | None = None,
) -> dict:
    """Create a new manifest record with a unique run ID."""
    payload = json_value(run_config or {})
    return {
        "schema_version": 2,
        "run_config": payload,
        "run_id": str(uuid.uuid4()),
        "experiment": experiment,
        "seed": seed,
        "source": source,
        "target": target,
        "status": "pending",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "completed_at": None,
        "model_hash": model_hash,
        "feature_mapping_hash": feature_hash,
        "configuration_hash": canonical_digest(payload),
        "source_split_hash": canonical_digest(source_split_manifest or {}),
        "source_split_manifest": source_split_manifest or {},
        "archive_hashes": json_value(archive_hashes),
        "attack_config": attack_config,
        "xai_config": xai_config,
        "risk_config": risk_config,
        "software_versions": _pkg_versions(),
        "git_commit": git_commit_hash(),
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
            "cuda_available": bool(torch.cuda.is_available()) if torch is not None else False,
            "cuda_device": (
                torch.cuda.get_device_name(0)
                if torch is not None and torch.cuda.is_available()
                else None
            ),
        },
        "output_hashes": {},
        "output_paths": {},
    }


def save_manifest(manifest: dict) -> Path:
    exp, seed = manifest["experiment"], manifest["seed"]
    MANIFEST_ROOT.mkdir(parents=True, exist_ok=True)
    p = MANIFEST_ROOT / f"{exp}_s{seed}_{manifest['run_id'][:8]}.json"
    if p.exists():
        previous = json.loads(p.read_text(encoding="utf-8"))
        if previous["run_id"] != manifest["run_id"] or previous["status"] in {"completed", "validated"}:
            raise FileExistsError(f"Refusing to replace sealed or unrelated manifest: {p}")
    pending = p.with_suffix(".pending")
    pending.write_text(json.dumps(json_value(manifest), indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(p)
    return p


def update_status(manifest: dict, status: str) -> dict:
    valid = {"pending", "running", "completed", "incomplete", "validated"}
    if status not in valid:
        raise ValueError(f"Invalid status: {status}")
    manifest["status"] = status
    if status in ("completed", "validated"):
        manifest["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return manifest


def register_output(manifest: dict, key: str, path: Path, *, run_dir: Path) -> dict:
    """Record SHA-256 hash of an output file in the manifest."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"Cannot register missing run output: {path}")
    if key in manifest["output_hashes"]:
        raise ValueError(f"Output already registered: {key}")
    root = Path(run_dir).resolve()
    manifest["output_paths"][key] = Path(path).resolve().relative_to(root).as_posix()
    manifest["output_hashes"][key] = _hash_file(path)
    return manifest


def validate_manifest(manifest: dict) -> list[str]:
    """Validate the frozen experiment provenance fields before accepting evidence."""
    required = (
        "run_id", "experiment", "seed", "model_hash",
        "feature_mapping_hash", "configuration_hash", "source_split_hash",
        "archive_hashes", "software_versions", "hardware", "git_commit",
    )
    missing = [
        key for key in required
        if key not in manifest or manifest[key] is None or manifest[key] == "" or manifest[key] == {}
    ]
    errors = [f"manifest missing required field: {key}" for key in missing]
    if manifest.get("schema_version") == 2:
        for field, digest in (("run_config", "configuration_hash"),
                              ("source_split_manifest", "source_split_hash")):
            if not manifest.get(field) or canonical_digest(manifest[field]) != manifest.get(digest):
                errors.append(f"Missing or changed {field}")
    return errors


def verify_outputs(manifest: dict, project: Path = Path(".")) -> list[str]:
    """Check every reference against its original run-local bytes."""
    errors = validate_manifest(manifest)
    paths = manifest.get("output_paths", {})
    hashes = manifest.get("output_hashes", {})
    if not paths or set(paths) != set(hashes) or not manifest.get("run_directory"):
        return errors + ["Missing or inconsistent output registry"]
    root = (project / manifest["run_directory"]).resolve()
    if not root.is_relative_to(project.resolve()):
        return errors + ["Run directory outside project"]
    for key, relative in paths.items():
        file = (root / relative).resolve()
        if not file.is_relative_to(root) or not file.is_file() or _hash_file(file) != hashes[key]:
            errors.append(f"Missing or changed output: {key}")
    if hashes.get("model_rf") != manifest.get("model_hash"):
        errors.append("Model digest mismatch")
    for key in set(manifest.get("required_outputs", [])) - hashes.keys():
        errors.append(f"Missing required output: {key}")
    split = manifest.get("source_split_manifest", {})
    bundle = split.get("bundle", {})
    expected_tag = f"{manifest['experiment']}_{manifest['source']}"
    if (bundle.get("tag") != expected_tag or bundle.get("seed") != manifest["seed"]
            or bundle != manifest.get("run_config", {}).get("split")
            or bundle.get("source_rows") != sum(
                part["rows"] for part in split.get("partitions", {}).values())):
        errors.append("Source cohort identity mismatch")
    for role in ("train", "calibration", "selection", "final_validation", "preprocessor"):
        record = bundle.get("files", {}).get(role, {})
        key = "partition_" + role
        if (not record or record.get("cohort_sha256") != bundle.get("cohort_sha256")
                or record.get("source_rows") != bundle.get("source_rows")
                or record.get("sha256") != hashes.get(key)
                or record.get("filename") != Path(paths.get(key, "")).name
                or not paths.get(key, "").startswith(f"processed/{expected_tag}_s{manifest['seed']}_4way_")):
            errors.append(f"Source artifact mismatch: {role}")
    return errors

"""Experiment manifest: unique run IDs, status lifecycle, and output hash registry.

Status lifecycle: pending -> running -> completed -> validated
An interrupted run stays 'incomplete', never becomes 'completed'.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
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
    split_blob = json.dumps(source_split_manifest or {}, sort_keys=True, default=str)
    config_blob = json.dumps(run_config or {}, sort_keys=True, default=str)
    return {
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
        "configuration_hash": hashlib.sha256(config_blob.encode()).hexdigest(),
        "source_split_hash": hashlib.sha256(split_blob.encode()).hexdigest(),
        "source_split_manifest": source_split_manifest or {},
        "archive_hashes": archive_hashes,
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
    }


def save_manifest(manifest: dict) -> Path:
    exp, seed = manifest["experiment"], manifest["seed"]
    MANIFEST_ROOT.mkdir(parents=True, exist_ok=True)
    p = MANIFEST_ROOT / f"{exp}_s{seed}_{manifest['run_id'][:8]}.json"
    with open(p, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return p


def update_status(manifest: dict, status: str) -> dict:
    valid = {"pending", "running", "completed", "incomplete", "validated"}
    if status not in valid:
        raise ValueError(f"Invalid status: {status}")
    manifest["status"] = status
    if status in ("completed", "validated"):
        manifest["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return manifest


def register_output(manifest: dict, key: str, path: Path) -> dict:
    """Record SHA-256 hash of an output file in the manifest."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"Cannot register missing run output: {path}")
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
    return [f"manifest missing required field: {key}" for key in missing]

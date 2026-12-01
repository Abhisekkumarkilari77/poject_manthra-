"""Experiment manifest: unique run IDs, status lifecycle, and output hash registry.

Status lifecycle: pending -> running -> completed -> validated
An interrupted run stays 'incomplete', never becomes 'completed'.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

MANIFEST_ROOT = Path("results/manifests")


def _pkg_versions() -> dict:
    return {
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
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
    return h.hexdigest()[:16]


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
) -> dict:
    """Create a new manifest record with a unique run ID."""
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
        "archive_hashes": archive_hashes,
        "attack_config": attack_config,
        "xai_config": xai_config,
        "risk_config": risk_config,
        "software_versions": _pkg_versions(),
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
    manifest["output_hashes"][key] = _hash_file(path)
    return manifest

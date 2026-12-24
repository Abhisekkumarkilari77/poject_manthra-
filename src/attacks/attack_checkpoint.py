"""Attack checkpoint manager with resume support and hash verification (Gap 4).

Checkpoints are written after every completed (experiment, seed, attack_type, budget)
combination. Incomplete checkpoints are never treated as complete.

Directory layout:
  results/checkpoints/<exp>/seed_<N>/<attack_type>_Q<budget>.json
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

CHECKPOINT_ROOT = Path("results/checkpoints")
VALID_STATUSES = {"pending", "running", "completed", "incomplete"}


def _hash_file(path: Path, chunk: int = 1 << 20) -> str:
    """SHA-256 of a file, streaming."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def checkpoint_path(exp: str, seed: int, attack_type: str, budget: int) -> Path:
    return CHECKPOINT_ROOT / exp / f"seed_{seed}" / f"{attack_type}_Q{budget}.json"


def load_checkpoint(exp: str, seed: int, attack_type: str, budget: int) -> dict | None:
    """Return checkpoint dict or None if it does not exist."""
    p = checkpoint_path(exp, seed, attack_type, budget)
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def is_completed(exp: str, seed: int, attack_type: str, budget: int) -> bool:
    """Return True only if checkpoint exists and status == 'completed'."""
    cp = load_checkpoint(exp, seed, attack_type, budget)
    return cp is not None and cp.get("status") == "completed"


def save_checkpoint(
    exp: str,
    seed: int,
    attack_type: str,
    budget: int,
    accounting: dict,
    model_hash: str,
    feature_hash: str,
    requested_samples: int,
    completed_samples: int,
    status: str = "completed",
    config_hash: str = "",
    result_row: dict | None = None,
    flow_results: list[dict] | None = None,
) -> Path:
    """Write a checkpoint. status must be 'completed' or 'incomplete'."""
    if status not in ("completed", "incomplete", "running"):
        raise ValueError(f"Invalid checkpoint status: {status}")
    p = checkpoint_path(exp, seed, attack_type, budget)
    p.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "experiment": exp,
        "seed": seed,
        "attack_type": attack_type,
        "budget": budget,
        "requested_samples": requested_samples,
        "completed_samples": completed_samples,
        "status": status,
        "model_hash": model_hash,
        "feature_mapping_hash": feature_hash,
        "config_hash": config_hash,
        "result_row": result_row,
        "flow_results": flow_results or [],
        **accounting,
    }
    with open(p, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    return p


def verify_checkpoint_hashes(
    exp: str,
    seed: int,
    attack_type: str,
    budget: int,
    model_hash: str,
    feature_hash: str,
    config_hash: str | None = None,
) -> None:
    """Raise RuntimeError if checkpoint hashes differ from current model/feature hashes."""
    cp = load_checkpoint(exp, seed, attack_type, budget)
    if cp is None:
        return
    if cp.get("model_hash") != model_hash:
        raise RuntimeError(
            f"Model hash mismatch for {exp}/seed_{seed}/{attack_type}_Q{budget}: "
            f"checkpoint={cp.get('model_hash')} current={model_hash}"
        )
    if cp.get("feature_mapping_hash") != feature_hash:
        raise RuntimeError(
            f"Feature hash mismatch for {exp}/seed_{seed}/{attack_type}_Q{budget}: "
            f"checkpoint={cp.get('feature_mapping_hash')} current={feature_hash}"
        )
    if config_hash is not None and cp.get("config_hash") != config_hash:
        raise RuntimeError(
            f"Configuration hash mismatch for {exp}/seed_{seed}/{attack_type}_Q{budget}: "
            f"checkpoint={cp.get('config_hash')} current={config_hash}"
        )


def hash_model(model_path: Path) -> str:
    """SHA-256 of a saved model file."""
    if not Path(model_path).exists():
        return "file_not_found"
    return _hash_file(Path(model_path))


def hash_features(feature_list: list[str], mapping_path: Path | None = None) -> str:
    """SHA-256 over ordered features and, when provided, mapping-file contents."""
    digest = hashlib.sha256()
    digest.update(json.dumps(feature_list, separators=(",", ":")).encode())
    if mapping_path is not None:
        digest.update(_hash_file(Path(mapping_path)).encode())
    return digest.hexdigest()


def list_incomplete(exp: str, seed: int) -> list[dict]:
    """Return all incomplete checkpoints for a given experiment/seed."""
    base = CHECKPOINT_ROOT / exp / f"seed_{seed}"
    if not base.exists():
        return []
    result = []
    for p in sorted(base.glob("*.json")):
        with open(p, encoding="utf-8") as f:
            cp = json.load(f)
        if cp.get("status") != "completed":
            result.append(cp)
    return result

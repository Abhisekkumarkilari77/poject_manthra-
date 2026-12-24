from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "results" / "audit"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def classify(path: Path) -> str:
    name = path.name.lower()
    if "synthetic" in name:
        return "synthetic"
    if path.stat().st_size == 0:
        return "empty"
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path, nrows=5)
        if "data_mode" in frame.columns:
            modes = set(frame["data_mode"].dropna().astype(str))
            if modes == {"real"}:
                return "valid_real_candidate"
            if "synthetic" in modes:
                return "synthetic"
        return "valid_or_incomplete"
    return "valid_or_incomplete"


def main() -> None:
    AUDIT.mkdir(parents=True, exist_ok=True)
    roots = [
        ROOT / "results" / "tables",
        ROOT / "results" / "reports",
        ROOT / "results" / "manifests",
        ROOT / "results" / "checkpoints",
    ]
    inventory = []
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if path.is_file():
                inventory.append({
                    "path": path.relative_to(ROOT).as_posix(),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256(path),
                    "classification": classify(path),
                })

    evidence = pd.DataFrame(inventory)
    evidence.to_csv(AUDIT / "evidence_inventory.csv", index=False)
    missing = []
    required = [
        "results/tables/main_results.csv",
        "results/tables/ablation_results.csv",
        "results/tables/selective_results.csv",
        "results/tables/attack_results.csv",
        "results/tables/attack_flow_results.csv",
        "results/tables/shap_reliability.csv",
        "results/tables/shap_pair_manifest.csv",
        "results/reports/remaining_gaps_status.json",
    ]
    for item in required:
        if not (ROOT / item).is_file():
            missing.append(item)
    (AUDIT / "missing_evidence.json").write_text(
        json.dumps({"missing": missing}, indent=2),
        encoding="utf-8",
    )
    print(evidence.to_string(index=False))
    print(f"\nInventory: {AUDIT / 'evidence_inventory.csv'}")
    print(f"Missing evidence: {AUDIT / 'missing_evidence.json'}")


if __name__ == "__main__":
    main()

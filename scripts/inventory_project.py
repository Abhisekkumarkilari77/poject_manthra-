"""Generate unified project, dataset, and historical evidence registries."""

from __future__ import annotations

import hashlib
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "unified" / "manifests"


def _sha256_small(path: Path, limit_mb: int = 20) -> str:
    if path.stat().st_size > limit_mb * 1024 * 1024:
        return "skipped_large_file"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_inventory() -> dict[str, int]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for folder, kind in [
        ("configs", "config"),
        ("src", "source"),
        ("scripts", "script"),
        ("tests", "test"),
        ("notebooks", "notebook"),
    ]:
        p = ROOT / folder
        if not p.exists():
            continue
        for f in sorted(p.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:
                rows.append(
                    {
                        "category": kind,
                        "path": str(f.relative_to(ROOT)).replace("\\", "/"),
                        "bytes": f.stat().st_size,
                        "sha256": _sha256_small(f),
                    }
                )
    pd.DataFrame(rows).to_csv(OUT_DIR / "project_inventory.csv", index=False)

    ds_rows = []
    ds_dir = ROOT / "Data_sets"
    if ds_dir.exists():
        for f in sorted(ds_dir.iterdir()):
            if f.is_file():
                ds_rows.append(
                    {
                        "name": f.name,
                        "bytes": f.stat().st_size,
                        "size_mb": round(f.stat().st_size / (1024 * 1024), 2),
                    }
                )
    pd.DataFrame(ds_rows).to_csv(OUT_DIR / "dataset_registry.csv", index=False)

    hist_rows = []
    for name in [
        "results/v3",
        "results/v8",
        "results/v9",
        "results/v10",
        "results/foundation",
        "results/replacement_classifier",
        "results/tables/remaining_gaps",
    ]:
        p = ROOT / name
        hist_rows.append(
            {
                "artifact_root": name,
                "exists": p.exists(),
                "file_count": sum(1 for x in p.rglob("*") if x.is_file()) if p.exists() else 0,
            }
        )
    pd.DataFrame(hist_rows).to_csv(OUT_DIR / "historical_evidence_registry.csv", index=False)
    return {"inventory": len(rows), "datasets": len(ds_rows), "historical_roots": len(hist_rows)}


if __name__ == "__main__":
    counts = build_inventory()
    print("Inventory generated:", counts)

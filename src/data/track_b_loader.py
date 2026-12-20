"""Track B dataset discovery and loading (NetFlow v2 CSV/Parquet/ZIP)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

EXPECTED_DATASETS = {
    "unsw": "NF-UNSW-NB15-v2",
    "ton": "NF-ToN-IoT-v2",
    "cic": "NF-CSE-CIC-IDS2018-v2",
}


def discover_track_b_files(data_dir: Path) -> dict[str, Path | None]:
    """Locate Track B dataset files or directories under data_dir."""
    found: dict[str, Path | None] = {k: None for k in EXPECTED_DATASETS}
    if not data_dir.exists():
        return found
    for key, token in EXPECTED_DATASETS.items():
        tok = token.lower()
        for entry in sorted(data_dir.iterdir()):
            if tok in entry.name.lower():
                found[key] = entry
                break
    return found


def load_track_b_dataframe(path: Path, nrows: int | None = None) -> pd.DataFrame:
    """Load a single Track B CSV, Parquet, or directory containing CSV/Parquet."""
    if path.is_dir():
        candidates = sorted(
            [p for p in path.rglob("*") if p.suffix.lower() in {".parquet", ".csv"}]
        )
        if not candidates:
            raise FileNotFoundError(f"No CSV or Parquet files found under {path}")
        target = candidates[0]
    else:
        target = path

    if target.suffix.lower() == ".parquet":
        df = pd.read_parquet(target)
        return df.head(nrows) if nrows is not None else df
    if target.suffix.lower() == ".csv":
        return pd.read_csv(target, nrows=nrows, low_memory=False)
    raise ValueError(f"Unsupported Track B format: {target}")

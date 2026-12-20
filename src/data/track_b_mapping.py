"""Feature mapping and leakage-exclusion helpers for Track B NetFlow v2."""

from __future__ import annotations

from pathlib import Path
import yaml


def load_track_b_config(config_path: Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_common_features(
    dataset_columns: dict[str, list[str]],
    config: dict,
) -> list[str]:
    """Return ordered intersection of non-leakage features across all datasets."""
    excluded = {c.upper() for c in config.get("excluded_leakage_columns", [])}
    col_sets = [
        {c for c in cols if c.upper() not in excluded}
        for cols in dataset_columns.values()
    ]
    if not col_sets:
        return []
    shared = set.intersection(*col_sets)
    preferred = config.get("required_common_features", [])
    ordered = [c for c in preferred if c in shared]
    extras = sorted(shared - set(ordered))
    return ordered + extras

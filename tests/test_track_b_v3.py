"""Tests for Track B NetFlow v3 discovery, schema, and group-disjoint splits."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import yaml

from src.data.track_b_loader import discover_track_b_files


def test_track_b_v3_discovery_and_schema():
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "configs" / "track_b_features.yaml").read_text(encoding="utf-8"))
    excluded = set(cfg["excluded_leakage_columns"])
    feats = set(cfg["required_common_features"])
    assert excluded.isdisjoint(feats)
    assert len(feats) == 47

    found = discover_track_b_files(root / "Data_sets")
    if all(v is not None for v in found.values()):
        for v in found.values():
            assert v.exists()


def test_group_disjoint_split_helper():
    from scripts.run_track_b_v3_pipeline import _group_disjoint_split

    df = pd.DataFrame(
        {
            "IPV4_SRC_ADDR": [f"10.0.0.{i % 20}" for i in range(200)],
            "IPV4_DST_ADDR": [f"192.168.1.{i % 10}" for i in range(200)],
            "PROTOCOL": [6 if i % 2 == 0 else 17 for i in range(200)],
            "Label": [i % 2 for i in range(200)],
        }
    )
    tr, ca, va, fv = _group_disjoint_split(df, seed=11)
    assert len(np.intersect1d(tr, ca)) == 0
    assert len(np.intersect1d(tr, va)) == 0
    assert len(np.intersect1d(ca, va)) == 0
    assert len(tr) + len(ca) + len(va) + len(fv) == 200

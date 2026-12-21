"""Tests for Phase 0-6 Uniform NFStream PCAP discovery, canonical 5-tuple mapping, and outputs."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

from scripts.extract_uniform_pcaps import discover_cic_pcaps
from src.data.uniform_ground_truth import _canonical_5tuple_keys


def test_canonical_5tuple_symmetry():
    s1 = _canonical_5tuple_keys(
        pd.Series(["10.0.0.1", "192.168.1.5"]),
        pd.Series([12345, 443]),
        pd.Series(["192.168.1.5", "10.0.0.1"]),
        pd.Series([443, 12345]),
        pd.Series([6, 6]),
    )
    assert s1.iloc[0] == s1.iloc[1]


def test_read_only_cic_discovery_and_audit():
    root = Path(__file__).resolve().parents[1]
    pcaps = discover_cic_pcaps(root / "Data_sets")
    if pcaps:
        assert len(pcaps) == 5
    audit_path = root / "results" / "uniform_resolution" / "mapping_audit.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        assert len(audit) == 5
        assert sum(r["n_matched_unambiguous"] for r in audit) > 2_000_000

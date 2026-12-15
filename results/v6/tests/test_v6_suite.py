"""Unit tests for QACS-IDS V6 Complete Three-Benchmark Validation (results/v6/)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import pandas as pd

from results.v3.common_v3_loader import snapshot_protected_files

V6_DIR = Path(__file__).resolve().parents[1]


class TestV6Suite(unittest.TestCase):
    def test_gap4_all6_directions(self) -> None:
        cfg = pd.read_csv(V6_DIR / "gap4/config_summary_all6.csv")
        self.assertEqual(len(cfg), 216)
        self.assertEqual(set(cfg["experiment"]), {f"E{i}" for i in range(1, 7)})
        self.assertTrue((cfg["n_total"] == 200).all())
        self.assertTrue((cfg["n_valid"] == 200).all())
        aud = json.loads((V6_DIR / "gap4/integrity_audit_new_12.json").read_text(encoding="utf-8"))
        self.assertEqual(aud["arithmetic_errors"], 0)
        self.assertEqual(aud["budget_overruns"], 0)
        self.assertTrue(aud["all_valid_perturbations"])

    def test_gap5_all6_directions(self) -> None:
        cells = pd.read_csv(V6_DIR / "gap5/cell_summary_all6.csv")
        self.assertEqual(len(cells), 72)
        self.assertEqual(int(cells["n_pairs"].sum()), 54000)
        self.assertEqual(set(cells["experiment"]), {f"E{i}" for i in range(1, 7)})

    def test_gap6_and_ablation(self) -> None:
        runs = pd.read_csv(V6_DIR / "gap6/gap6_strategy_runs_all18.csv")
        self.assertEqual(len(runs), 90)
        abl = pd.read_csv(V6_DIR / "ablation/three_signal_ablation_all.csv")
        self.assertEqual(len(abl), 810)
        self.assertEqual(set(abl["method"]), {"U", "D", "V", "UV", "DV", "UD", "A7", "margin", "marginD"})

    def test_lodo_all9_runs(self) -> None:
        runs = pd.read_csv(V6_DIR / "lodo/lodo_runs_all9.csv")
        self.assertEqual(len(runs), 9)
        self.assertEqual(set(runs["lodo_experiment"]), {"LODO_CIC", "LODO_UNSW", "LODO_TON"})

    def test_integrity_and_docs(self) -> None:
        aud = json.loads((V6_DIR / "integrity/integrity_audit_v6.json").read_text(encoding="utf-8"))
        self.assertTrue(aud["protected_files_unchanged"])
        self.assertEqual(aud["protected_files_count"], 164)
        self.assertTrue(aud["v5_confirmation_lock_preserved"])
        self.assertEqual(len(snapshot_protected_files()), 164)
        for doc in ("V6_SCIENTIFIC_REPORT.md", "FINAL_GAP_STATUS.md", "FINAL_LIMITATIONS.md", "IEEE_RESULTS_SUMMARY.md"):
            self.assertTrue((V6_DIR / "docs" / doc).exists())
        mat = pd.read_csv(V6_DIR / "FINAL_COMPLETION_MATRIX.csv")
        self.assertEqual(len(mat), 9)


if __name__ == "__main__":
    unittest.main()

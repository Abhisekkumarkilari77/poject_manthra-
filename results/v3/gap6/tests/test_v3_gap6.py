"""Unit tests for Gap 6 V3 18-run XAI latency & fidelity study."""

import json
import unittest
from pathlib import Path

import pandas as pd

V3_G6 = Path(__file__).resolve().parents[1]


class Gap6V3Tests(unittest.TestCase):
    def test_all_18_runs_and_h6_supported(self):
        df = pd.read_csv(V3_G6 / "tables/xai_latency_6dir.csv")
        self.assertEqual(set(df["experiment"].unique()), {"E1", "E2", "E3", "E4", "E5", "E6"})
        self.assertEqual(len(df), 18 * 4)
        h6 = pd.read_csv(V3_G6 / "tables/h6_statistical_results.csv")
        frozen = h6[h6["strategy"] == "risk_triggered_frozen"].iloc[0]
        self.assertTrue(bool(frozen["meets_10pct_all_runs"]))
        self.assertLessEqual(float(frozen["max_abs_fidelity_diff"]), 1e-8)
        self.assertLess(float(frozen["p_holm_run18"]), 0.05)

    def test_protected_files_intact(self):
        ver = json.loads((V3_G6 / "manifests/protected_files_verification.json").read_text(encoding="utf-8"))
        self.assertTrue(ver["all_unchanged"])
        self.assertEqual(ver["protected_file_count"], 164)


if __name__ == "__main__":
    unittest.main()

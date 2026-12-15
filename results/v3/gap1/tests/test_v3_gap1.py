"""Unit tests for Gap 1 V3 6-direction cross-benchmark evaluation."""

import json
import unittest
from pathlib import Path

import pandas as pd

V3_G1 = Path(__file__).resolve().parents[1]


class Gap1V3Tests(unittest.TestCase):
    def test_all_6_directions_and_18_runs_present(self):
        df = pd.read_csv(V3_G1 / "tables/gap1_6dir_results.csv")
        self.assertEqual(set(df["experiment"].unique()), {"E1", "E2", "E3", "E4", "E5", "E6"})
        self.assertEqual(len(df), 18)

    def test_h1_supported_across_6_directions(self):
        h1 = pd.read_csv(V3_G1 / "tables/h1_6dir_statistical_results.csv")
        row = h1[h1["test_level"] == "direction_means_6pairs"].iloc[0]
        self.assertEqual(int(row["n_pairs"]), 6)
        self.assertLess(float(row["p_holm"]), 0.05)
        self.assertTrue(bool(row["significant_0_05"]))

    def test_zero_leakage_and_protected_files_intact(self):
        for exp in ("E2", "E4", "E5", "E6"):
            for seed in (11, 22, 42):
                audit = json.loads((V3_G1 / f"runs/{exp}_s{seed}/leakage_audit.json").read_text(encoding="utf-8"))
                self.assertTrue(audit["passed"])
                self.assertEqual(len(audit["violations"]), 0)
        ver = json.loads((V3_G1 / "manifests/protected_files_verification.json").read_text(encoding="utf-8"))
        self.assertTrue(ver["all_unchanged"])
        self.assertEqual(ver["protected_file_count"], 164)


if __name__ == "__main__":
    unittest.main()

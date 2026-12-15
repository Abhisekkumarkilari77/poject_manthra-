"""Unit tests for Gap 2 V3 18-run ablation study."""

import json
import unittest
from pathlib import Path

import pandas as pd

V3_G2 = Path(__file__).resolve().parents[1]


class Gap2V3Tests(unittest.TestCase):
    def test_all_18_runs_and_8_arms_present(self):
        ab = pd.read_csv(V3_G2 / "tables/ablation_6dir.csv")
        self.assertEqual(set(ab["experiment"].unique()), {"E1", "E2", "E3", "E4", "E5", "E6"})
        self.assertEqual(len(ab["ablation"].unique()), 8)
        self.assertEqual(len(ab), 18 * 8 * 4 * 3)

    def test_protected_files_intact(self):
        ver = json.loads((V3_G2 / "manifests/protected_files_verification.json").read_text(encoding="utf-8"))
        self.assertTrue(ver["all_unchanged"])
        self.assertEqual(ver["protected_file_count"], 164)


if __name__ == "__main__":
    unittest.main()

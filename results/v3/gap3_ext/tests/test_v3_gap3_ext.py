"""Unit tests for Gap 3 V3 Extension (6 directions + E3-HGB study)."""

import json
import unittest
from pathlib import Path

import pandas as pd

V3_G3E = Path(__file__).resolve().parents[1]


class Gap3ExtV3Tests(unittest.TestCase):
    def test_6_directions_and_retrained_e3_present(self):
        cov = pd.read_csv(V3_G3E / "tables/coverage_6dir.csv")
        self.assertEqual(set(cov["experiment"].unique()), {"E1", "E2", "E3", "E4", "E5", "E6"})
        e3 = pd.read_csv(V3_G3E / "tables/retrained_e3_selective.csv")
        self.assertEqual(len(e3), 6)
        self.assertGreater(e3["accepted_attack_recall"].max(), 0.10)

    def test_protected_files_intact(self):
        ver = json.loads((V3_G3E / "manifests/protected_files_verification.json").read_text(encoding="utf-8"))
        self.assertTrue(ver["all_unchanged"])
        self.assertEqual(ver["protected_file_count"], 164)


if __name__ == "__main__":
    unittest.main()

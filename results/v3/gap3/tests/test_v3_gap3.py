"""Unit tests for Gap 3 V3 scientific validation pipeline."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
V3_DIR = ROOT / "results/v3/gap3"
sys.path.insert(0, str(V3_DIR))

from run_v3_pipeline import (  # noqa: E402
    compute_aurc_eaurc,
    deterministic_rank_mask,
    evaluate_acceptance_metrics,
    group_inverse_weights,
    stable_tie_keys,
)


class TestGap3V3(unittest.TestCase):
    def test_group_inverse_weights_equal_per_group(self):
        groups = np.array([10, 10, 10, 20, 30, 30])
        w = group_inverse_weights(groups)
        self.assertAlmostEqual(w[0] + w[1] + w[2], w[3], places=8)
        self.assertAlmostEqual(w[4] + w[5], w[3], places=8)

    def test_deterministic_rank_mask_exact_count_and_tie_break(self):
        scores = np.array([0.1, 0.2, 0.2, 0.2, 0.9])
        elig = np.array([True, True, True, True, True])
        ties = stable_tie_keys(np.arange(5), "test", "ns")
        mask1, ord1 = deterministic_rank_mask(scores, elig, ties, 80)
        mask2, ord2 = deterministic_rank_mask(scores, elig, ties, 80)
        self.assertEqual(int(mask1.sum()), 4)
        self.assertTrue(np.array_equal(mask1, mask2))
        self.assertTrue(np.array_equal(ord1, ord2))

    def test_aurc_oracle_bounds(self):
        risk = np.array([0.1, 0.2, 0.8, 0.9])
        err = np.array([0.0, 0.0, 1.0, 1.0])
        elig = np.ones(4, dtype=bool)
        aurc, eaurc = compute_aurc_eaurc(risk, err, elig)
        self.assertAlmostEqual(eaurc, 0.0, places=8)
        self.assertGreaterEqual(aurc, 0.0)

    def test_attack_aware_metrics_do_not_count_inspected_as_detected(self):
        mask = np.array([True, True, False, False])
        y_true = np.array([1, 1, 1, 0])
        y_pred = np.array([1, 0, 1, 0])
        groups = np.array([1, 2, 3, 4])
        elig = np.ones(4, dtype=bool)
        m = evaluate_acceptance_metrics(mask, y_true, y_pred, groups, elig)
        # Total attacks = 3; 1 TP accepted, 1 FN accepted, 1 attack inspected
        self.assertAlmostEqual(m["accepted_attack_recall"], 0.5)
        self.assertAlmostEqual(m["overall_auto_attack_recall"], 1.0 / 3.0)
        self.assertAlmostEqual(m["attack_escape_rate"], 1.0 / 3.0)
        self.assertAlmostEqual(m["attack_inspection_rate"], 1.0 / 3.0)

    def test_v3_artifacts_and_protected_files_intact(self):
        ver = json.loads((V3_DIR / "manifests/protected_files_verification.json").read_text(encoding="utf-8"))
        self.assertTrue(ver["all_unchanged"])
        self.assertGreaterEqual(ver["protected_file_count"], 100)
        p3 = pd.read_csv(V3_DIR / "phase3/coverage_control_results.csv")
        self.assertEqual(len(p3[p3["protocol"] == "B_fixed_ranking"]), 2 * 3 * 3 * 5)


if __name__ == "__main__":
    unittest.main()

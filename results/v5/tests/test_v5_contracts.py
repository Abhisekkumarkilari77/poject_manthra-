"""V5 Regression & Release Checklist Contract Tests."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

V5_DIR = Path(__file__).resolve().parents[1]
ROOT = V5_DIR.parents[1]
sys.path.insert(0, str(ROOT))

from results.v5.calibration import ValidatorOutput, fit_policy  # noqa: E402
from results.v5.verify import verify_manifests, verify_tables  # noqa: E402
from src.utils.leakage import DataSplit  # noqa: E402


class TestV5Contracts(unittest.TestCase):
    def test_fit_policy_rejects_target_role_and_misaligned_ids(self):
        n = 20
        rng = np.random.default_rng(11)
        row_ids = np.arange(n, dtype=np.int64)
        y = np.array([0, 1] * (n // 2), dtype=np.int64)
        p = np.clip(rng.uniform(0.1, 0.9, size=n), 0.01, 0.99)
        d = rng.uniform(0.0, 1.0, size=n)
        v = np.zeros(n, dtype=np.float64)
        h = np.zeros(n, dtype=bool)
        h[0] = True  # valid incorrect vs invalid correct fixture
        pred = (p >= 0.5).astype(np.int64)

        vo = ValidatorOutput(hard_invalid=h, violations=v, positions="bad_pos", source_digest="src")
        bad_split = DataSplit("src", "target_test", row_ids, y, None)
        with self.assertRaises(ValueError):
            fit_policy(
                split=bad_split,
                row_ids=row_ids,
                source_digest="src",
                validator_output=vo,
                probabilities=p,
                domain=d,
                predicted_label=pred,
                threshold=0.5,
            )

        # Reject target-label leakage / wrong prediction threshold
        sel_split = DataSplit("src", "source_val", row_ids, y, None)
        from results.v5.base import digest
        vo_ok = ValidatorOutput(hard_invalid=h, violations=v, positions=digest(row_ids), source_digest="src")
        with self.assertRaises(ValueError):
            fit_policy(
                split=sel_split,
                row_ids=row_ids,
                source_digest="src",
                validator_output=vo_ok,
                probabilities=p,
                domain=d,
                predicted_label=1 - pred,
                threshold=0.5,
            )

    def test_masks_splits_and_manifests_verify(self):
        m_res = verify_manifests()
        t_res = verify_tables()
        self.assertGreaterEqual(m_res["manifests_checked"], 10)
        self.assertEqual(t_res["mask_parity_rows"], 54)
        self.assertFalse(t_res["independent_cohorts_available"])

    def test_automatic_recall_never_exceeds_ungated_recall(self):
        ps = pd.read_csv(V5_DIR / "tables/policy_summary.csv")
        r0_100 = float(ps[(ps["protocol"] == "matched") & (ps["classifier"] == "R0") & (ps["level"] == 100)]["overall_auto_attack_recall"].iloc[0])
        r0_sub = ps[(ps["protocol"] == "matched") & (ps["classifier"] == "R0") & (ps["level"] < 100)]
        self.assertTrue((r0_sub["overall_auto_attack_recall"] <= r0_100 + 1e-12).all())


if __name__ == "__main__":
    unittest.main()

import csv
import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

V3_G4 = Path(__file__).resolve().parents[1]
ROOT = V3_G4.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(V3_G4))

from clean_audit import counts  # noqa: E402
from run_v3_gap4 import FastNumpyQACS  # noqa: E402
from src.defense.constraints import ConstraintValidator  # noqa: E402
from validate_robustness_package import FEATURE_COLS, validate_robustness_dataframe  # noqa: E402


class CleanAuditTests(unittest.TestCase):
    def test_partition_excludes_benign(self):
        self.assertEqual(
            counts([1, 1, 1, 1, 0], [1, 1, 0, 0, 1], [1, 0, 0, 1, 1]),
            dict(attacks=4, A=1, B=1, C=2, missed_inspected=1),
        )

    def test_no_detections(self):
        self.assertEqual(counts([1], [0], [1])["A"], 0)

    def test_misaligned(self):
        with self.assertRaises(ValueError):
            counts([1, 0], [1], [1, 0])

    def test_missing_decision(self):
        with self.assertRaises(ValueError):
            counts([1], [1], [float("nan")])

    def test_clean_lineage_is_complete(self):
        path = V3_G4 / "phase1/clean_cohort_counts.csv"
        audit = json.loads((V3_G4 / "manifests/protected_files_verification.json").read_text())
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), audit["clean_counts_sha256"])
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 6)
        self.assertEqual(
            {(r["experiment"], int(r["seed"])) for r in rows},
            {(e, s) for e in ("E1", "E3") for s in (11, 22, 42)},
        )
        for r in rows:
            self.assertEqual(sum(int(r[k]) for k in "ABC"), int(r["attacks"]))
            self.assertLessEqual(int(r["missed_inspected"]), int(r["C"]))


class RobustnessV3Tests(unittest.TestCase):
    def test_numpy_constraints_match_constraint_validator(self):
        cv = ConstraintValidator(str(ROOT / "configs/constraints.yaml"))
        rng = np.random.default_rng(7)
        for _ in range(50):
            x = np.array([
                float(rng.uniform(-0.5, 10.0)),
                float(rng.integers(-2, 50)),
                float(rng.integers(-2, 50)),
                0.0,
                0.0,
                0.0,
            ])
            x = FastNumpyQACS.recompute_derived_np(x)
            v_np, h_np = FastNumpyQACS.check_valid_np(x)
            df = pd.DataFrame([x], columns=FEATURE_COLS)
            v_cv, h_cv = cv.score(df)
            self.assertAlmostEqual(v_np, float(v_cv[0]), places=6)
            self.assertEqual(h_np, bool(h_cv[0]))

    def test_validator_rejects_math_mismatch_and_100_tree(self):
        flow_df = pd.read_csv(V3_G4 / "phase3/attack_flow_results.csv")
        res = validate_robustness_dataframe(flow_df)
        self.assertTrue(res["passed"])
        self.assertEqual(res["total_rows"], 14400)

        bad_math = flow_df.copy()
        bad_math.loc[0, "total_packets"] += 99.0
        with self.assertRaisesRegex(ValueError, "arithmetic"):
            validate_robustness_dataframe(bad_math)

        bad_tree = flow_df.copy()
        bad_tree.loc[0, "n_estimators"] = 100
        with self.assertRaisesRegex(ValueError, "200-tree"):
            validate_robustness_dataframe(bad_tree)

        bad_budget = flow_df.copy()
        bad_budget.loc[0, "attempted_queries"] = int(bad_budget.loc[0, "budget"]) + 1
        with self.assertRaisesRegex(ValueError, "Budget overrun"):
            validate_robustness_dataframe(bad_budget)

    def test_h4_results_and_protected_files_intact(self):
        h4 = pd.read_csv(V3_G4 / "phase5/h4_statistical_results.csv")
        self.assertEqual(len(h4), 14)
        p_valid = h4["p_holm"].dropna()
        self.assertTrue((p_valid >= 0.0).all() and (p_valid <= 1.0).all())
        ver = json.loads((V3_G4 / "manifests/protected_files_verification.json").read_text())
        self.assertTrue(ver["all_unchanged"])
        self.assertEqual(ver["protected_file_count"], 164)


if __name__ == "__main__":
    unittest.main()

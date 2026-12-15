"""Unit and integration checks for the V4 release. Run from the project root."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, P, RUNS, MASKS, read, complete, indexed, cached, runid
from inventory import check_identity
from gap1_transfer import validate_binding
from inference import exact, holm, directional, independent_enumeration
from measurement import metrics, rank, prefix, tie_keys
from gap2_fusion import fit_lr
from gap3_selection import pair_rf


class Contracts(unittest.TestCase):
    def test_swapped_control(self):
        wrong = dict(
            experiment="WITHIN_CIC",
            source="cic",
            target="cic",
            seed=11,
            decision_threshold=0.5,
        )
        with self.assertRaisesRegex(ValueError, "Swapped"):
            check_identity(wrong, "WITHIN_E1", "cic", "cic", 11, 0.5)

    def test_duplicate_key(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            indexed(pd.DataFrame({"experiment": ["E1"] * 2, "seed": [11, 11]}))

    def test_model_hash(self):
        fake = SimpleNamespace(
            experiment="E1",
            source="cic",
            control_id="WITHIN_E1",
            model_sha256="forged",
            model_path="README.md",
        )
        with self.assertRaisesRegex(ValueError, "Wrong forest"):
            validate_binding(fake)

    def test_feature_order(self):
        from inventory import score

        with self.assertRaisesRegex(ValueError, "features"):
            score(None, SimpleNamespace(raw=pd.DataFrame({"wrong": [1]})))

    def test_target_tuning(self):
        for role in ("source_final_validation", "target_test"):
            with self.assertRaisesRegex(ValueError, "source selection"):
                fit_lr({"y": np.ones(2)}, role, 42)

    def test_exact_test(self):
        d = np.array([-0.397, -0.763, 0.052, -0.345, -0.081, -0.251])
        self.assertEqual(exact(d, "two-sided"), (1.0, 0.0625))
        self.assertEqual(independent_enumeration(d), 0.0625)
        self.assertEqual(exact([0, 0], "greater"), (0, 1))
        self.assertEqual(exact([0, 1, 1], "greater"), (3, 0.25))
        self.assertEqual(exact(np.ones(6), "greater")[1], 1 / 64)

    def test_holm_and_unavailable(self):
        frame = holm(pd.DataFrame({"p_raw": [0.2, 0.01, 0.012, np.nan]}), 4)
        np.testing.assert_allclose(frame.p_holm, [0.4, 0.04, 0.04, np.nan])
        pairs = pd.DataFrame(sorted(RUNS), columns=["experiment", "seed"])
        pairs["effect"] = 1.0
        pairs.loc[2, "effect"] = np.nan
        self.assertTrue(np.isnan(directional(pairs, "H2")["p_raw"]))

    def test_ties_survive_permutation(self):
        ids = np.arange(100)

        def chosen(index):
            keys = tie_keys(index, "features", 42, "primary")
            order = rank(np.zeros(len(ids)), np.ones(len(ids), bool), keys)
            return index[order[:50]]

        np.testing.assert_array_equal(chosen(ids), chosen(ids[::-1]))
        self.assertEqual(len(np.unique(chosen(ids))), 50)

    def test_eligibility(self):
        order = rank(
            np.array([0, 0.2, np.nan, 0.1]),
            np.array([False, True, True, True]),
            np.arange(4),
        )
        self.assertIsNone(prefix(order, 4, 80))
        self.assertEqual(prefix(order, 4, 50).tolist(), [False, True, False, True])

    def test_dispositions(self):
        m = metrics([1, 1, 1, 0], [1, 1, 0, 1], np.array([1, 0, 1, 0], bool))
        self.assertTrue(np.isnan(m["fpr_accepted"]))
        self.assertIn("zero_accepted_benign", m["reason"])
        self.assertEqual(m["overall_auto_attack_recall"], 1 / 3)
        self.assertEqual(m["accepted_attack_recall"], 0.5)
        self.assertEqual(m["detected_then_referred"], 1)
        self.assertEqual(
            m["fn_accepted"] + m["tp_accepted"] + m["inspected_attacks"], 3
        )

    def test_missing_baseline(self):
        frame = pd.DataFrame(sorted(RUNS), columns=["experiment", "seed"])
        with self.assertRaisesRegex(ValueError, "18-run"):
            pair_rf(frame.iloc[1:], frame, 80, "selective_risk")


class Replay(unittest.TestCase):
    def test_direction_reproduction(self):
        if not (ROOT / "results/v4/reassessment/tables/h1_tests.csv").exists():
            self.skipTest("Run gap1 to check empirical outputs")
        p = complete(read("h1_pairs"))
        d = directional(p, "H1")
        self.assertEqual(d["p_raw"], 0.0625)
        self.assertEqual(d, directional(p.sample(frac=1, random_state=5), "H1"))

    def test_masks_and_constant_signal(self):
        if not (MASKS / "E6_s42.npz").exists():
            self.skipTest("Run gap3 to check empirical masks")
        if not (ROOT / "results/v4/reassessment/cache/E1_s11.npz").exists():
            self.skipTest("Rebuild the derived score cache with --stage inventory")
        for r in complete(read("run_inventory")).itertuples():
            data = cached(r)
            h = data["target_hard_invalid"]
            self.assertTrue((data["target_V"][~h] == 0).all())
            with np.load(MASKS / (runid(r.experiment, r.seed) + ".npz")) as z:
                self.assertEqual(r.target_digest, str(z["target_digest"]))
                for lvl in P["H3"]["levels"]:
                    mask = z[f"B_qacs_original_{lvl}"]
                    self.assertFalse(mask[h].any())
                    self.assertEqual(int(mask.sum()), len(h) * lvl // 100)


if __name__ == "__main__":
    unittest.main()

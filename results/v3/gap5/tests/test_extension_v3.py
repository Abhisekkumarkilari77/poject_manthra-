"""Six-direction invariants, including TreeSHAP agreement on repeated splits."""
import sys
import unittest
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

G5 = Path(__file__).resolve().parents[1]
V3 = G5.parent
sys.path[:0] = [str(G5), str(V3 / "gap4"), str(V3.parents[1])]
from background_shap import explain
from src.explainability.shap_explainer import RFShap
from extension_audit import snapshot, LOCK, load
from extension_analysis import infer
from run_v3_gap4_ext import validate_6dir, DEST, holm_adjust


class TestSixDirectionExtension(unittest.TestCase):
    def test_exact_background_interactions(self):
        rng = np.random.default_rng(55)
        x = rng.integers(-3, 4, size=(250, 6)).astype("f")
        y = ((x[:, 0] * x[:, 1] + abs(x[:, 3])) > 2).astype(int)
        rf = RandomForestClassifier(n_estimators=15, max_depth=9, random_state=33).fit(
            x, y
        )
        e = RFShap(rf, x, max_bg=200)
        actual, _ = explain(e, x[:35], 2)
        np.testing.assert_allclose(e.phi(x[:35]), actual, atol=2e-6, rtol=0)
        self.assertEqual(e.exp.data.shape, (200, 6))

    def test_locked_inventory(self):
        lock = load(LOCK)
        self.assertEqual(len(lock["models"]), 12)
        self.assertEqual(len(lock["protected"]), 164)
        self.assertEqual(lock["protected"], snapshot())

    def test_grid_and_rejections(self):
        df = pd.read_csv(DEST, dtype={"target_group_hash": str})
        self.assertEqual(validate_6dir(df)["input_hashes"], 43200)
        for column, value in [
            ("budget", 0),
            ("scored_input_sha256", "wrong"),
            ("model_hash", "fake"),
            ("attempted_queries", 251),
            ("packet_rate", -1),
            ("target_group_hash", "wrong"),
        ]:
            with self.subTest(column=column), self.assertRaises(ValueError):
                bad = df.copy()
                bad.loc[15000, column] = value
                validate_6dir(bad)
        with self.assertRaises(ValueError):
            validate_6dir(pd.concat([df, df.iloc[[0]]]))

    def test_h4_holm_and_ties(self):
        d = pd.read_csv(V3 / "gap4_ext/phase5/h4_6dir_statistical_results.csv")
        self.assertEqual(len(d), 42)
        self.assertTrue(d.p_holm.between(0, 1).all())
        np.testing.assert_allclose(d.p_holm, holm_adjust(d.p_raw.to_numpy()))
        self.assertTrue(d.loc[d.stat == 0, "p_raw"].eq(1).all())

    def test_separate_h5_families(self):
        z = V3 / "gap5_ext"
        cells = pd.read_csv(z / "phase3/shap_reliability_6dir.csv")
        self.assertEqual(len(cells), 72)
        self.assertEqual(cells.n_pairs.sum(), 54000)
        self.assertTrue(
            cells.groupby(["experiment", "seed"]).bg_sha256.nunique().eq(1).all()
        )
        audit = pd.read_csv(z / "manifests/pair_lineage.csv")
        self.assertEqual(len(audit), 18)
        self.assertTrue(audit.max_bg.eq(200).all())
        tests = pd.read_csv(z / "phase4/h5_6dir_statistical_results.csv")
        self.assertEqual(set(tests.unit), {"flow", "feature_group"})
        for _, family in tests.groupby("unit"):
            self.assertEqual(len(family), 6)
            np.testing.assert_allclose(
                family.p_holm, holm_adjust(family.p_raw.to_numpy()), rtol=1e-10, atol=0
            )
        pairs = tests.pivot(index="experiment", columns="unit", values="n_units")
        self.assertTrue((pairs.feature_group <= pairs.flow).all())

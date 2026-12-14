import unittest
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shap_audit import holm, validate_pairs, ROOT
from src.explainability.reliability import consistency


class ExplanationTests(unittest.TestCase):
    def test_holm_order_and_monotonicity(self):
        np.testing.assert_allclose(holm([.05,.01,.011]),[.05,.03,.03])

    def test_singleton(self):
        self.assertTrue(np.isnan(consistency([[1]],[[1]])))

    def test_parent_and_pair_integrity(self):
        base = ROOT/'results/tables'
        parents = pd.read_csv(ROOT/'results/v3/gap4/phase1/clean_cohort_counts.csv')
        parents = parents.set_index(['experiment','seed']).to_dict('index')
        scores = pd.read_csv(base/'shap_reliability.csv').query("condition_status == 'complete'")
        pairs = pd.read_csv(base/'shap_pair_manifest.csv')
        self.assertEqual(len(validate_pairs(pairs,scores,parents)),18)
        with self.assertRaises(ValueError):
            validate_pairs(pairs,scores.iloc[:-1],parents)
        with self.assertRaises(ValueError):
            validate_pairs(pairs.iloc[1:],scores,parents)
        with self.assertRaises(ValueError):
            validate_pairs(pairs.assign(model_hash='old'),scores,parents)

"""Small deterministic tests. No checkpoint, target data, archive or training needed."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"implementation"))
import numpy as np
from selective import (bootstrap, curve, fixed_mask, gate, holm, metrics, paired_effect, rankings,
                       source_cutoffs, validate_splits)


class SelectionTests(unittest.TestCase):
    def test_equal_group_weights_and_replication(self):
        def choose(times):
            groups = np.array([0]*times + [1, 2, 3, 4])
            return source_cutoffs(groups/5., np.zeros(len(groups), bool), groups, role="source_selection")[0]
        first, bigger = choose(1), choose(100)
        self.assertEqual(first["80"]["tau"], bigger["80"]["tau"])
        self.assertEqual(bigger["80"]["tau"], .6)
        self.assertEqual(bigger["80"]["original_tau"], 0.)
        self.assertEqual(bigger["80"]["group_mass_accepted"], .8)

    def test_cutoff_keeps_all_ties(self):
        a = np.ones(6)
        hard = np.zeros(6, bool)
        cuts, _ = source_cutoffs(a, hard, np.arange(6), role="source_selection")
        self.assertTrue(gate(a, hard, cuts["70"]["tau"]).all())

    def test_forbidden_calibration_roles(self):
        for role in ("target", "source_train", "source_calibration", "source_final_validation"):
            with self.assertRaises(ValueError):
                source_cutoffs(np.ones(1), np.zeros(1, bool), np.ones(1), role=role)

    def test_disjoint_groups_and_rows(self):
        g = np.array([1, 2, 1, 3])
        validate_splits(g, dict(a=[0, 2], b=[1, 3]))
        for b in (dict(a=[0, 1], b=[2, 3]), dict(a=[0, 2], b=[1, 2])):
            with self.assertRaises(ValueError):
                validate_splits(g, b)

    def test_nonfinite_hard_and_infeasible(self):
        risk = np.array([np.nan, np.inf, -np.inf, 0., .4, .1])
        hard = np.array([0, 0, 0, 1, 0, 0], bool)
        np.testing.assert_array_equal(gate(risk, hard, .5), [False]*4 + [True]*2)
        orders = rankings(risk, np.ones(6), hard, np.arange(6), "x", 11)
        for order in orders.values():
            self.assertEqual(set(order), {4, 5})
            with self.assertRaises(ValueError):
                fixed_mask(order, 6, 70)
        with self.assertRaises(ValueError):
            source_cutoffs(risk[:4], hard[:4], np.arange(4), role="source_selection")

    def test_deterministic_ties_reorder_and_repeat(self):
        ids = np.array([83, 5, 902, 101, 1, 18, 98, 9, 61, 120])
        def ordered(x):
            return {key: x[v] for key, v in rankings(np.ones(10), np.ones(10)*.5,
                    np.zeros(10, bool), x, "unsw", 11).items()}
        a, b, again = ordered(ids), ordered(ids[::-1]), ordered(ids)
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])
            np.testing.assert_array_equal(a[k], again[k])
        self.assertFalse(np.array_equal(a["qacs"], a["random"]))
        with self.assertRaises(ValueError):
            ordered(np.ones(10, int))

    def test_integer_coverage_and_nested_prefixes(self):
        order = np.arange(82332)[::-1]
        prev = np.zeros(len(order), bool)
        for c, expected in zip((70, 80, 90), (57632, 65865, 74098)):
            mask = fixed_mask(order, len(order), c)
            self.assertEqual(mask.sum(), expected)
            self.assertFalse((prev & ~mask).any())
            prev = mask


class MeasurementTests(unittest.TestCase):
    def test_empty_acceptance(self):
        m = metrics(np.array([0, 1]), np.array([1, 1]), np.zeros(2, bool))
        self.assertEqual(m["n_inspect"], 2)
        for name in ("selective_risk", "fpr_accepted", "attack_recall_accepted", "macro_f1"):
            self.assertTrue(np.isnan(m[name]))
        self.assertTrue(np.isnan(curve(np.ones(2, bool), np.array([], int))[1]["aurc"]))

    def test_missing_class(self):
        for label, field in ((1, "fpr_accepted"), (0, "attack_recall_accepted")):
            a = np.full(3, label)
            values = metrics(a, a, np.ones(3, bool))
            self.assertTrue(np.isnan(values[field]) and np.isnan(values["macro_f1"]))
            self.assertEqual(values["selective_risk"], 0)

    def test_accepted_denominators_and_macro_f1(self):
        m = metrics(np.array([0, 0, 0, 1, 1]), np.array([1, 0, 1, 0, 1]),
                    np.array([True, True, False, True, True]))
        self.assertEqual(m["coverage"], .8)
        self.assertEqual(m["inspection_rate"], .2)
        for k in ("selective_risk", "fpr_accepted", "attack_recall_accepted", "macro_f1"):
            self.assertEqual(m[k], .5)

    def test_curve_known_area_and_oracle(self):
        errors = np.array([True, False, False])
        path, areas = curve(errors, np.arange(3))
        np.testing.assert_allclose(path, [1., .5, 1/3])
        self.assertAlmostEqual(areas["aurc"], 11/18)
        self.assertAlmostEqual(areas["e_aurc"], .5)
        self.assertEqual(curve(errors, np.array([1, 2, 0]))[1]["e_aurc"], 0)

    def test_matched_counts_and_holm(self):
        counts = paired_effect(np.array([1, 0, 0]), np.array([0, 1, 0]), np.ones(3, bool),
                               "fpr_accepted", np.array([0, 0, 1]))
        np.testing.assert_array_equal(counts, [[1, 1], [0, 1]])
        np.testing.assert_allclose(holm([.03, .01, .02, .7]), [.06, .04, .06, .7])

    def test_paired_group_draws(self):
        arr = np.ones((7, 3, 2, 3, 2))
        arr[..., 1] = 3
        arr[:, :, :, 0, 0] = np.arange(7)[:, None, None] % 2
        bundle = {k: arr for k in (11, 22, 42)}
        first = bootstrap("E1", bundle, draws=99)
        self.assertEqual(first, bootstrap("E1", bundle, draws=99))
        self.assertEqual(first[0]["groups"], 7)
        self.assertAlmostEqual(first[0]["qacs_minus_baseline"], 1/7-1/3)
        self.assertEqual(first[0]["independent_cohorts"], 0)
        with self.assertRaises(ValueError):
            bootstrap("E1", {11: arr}, draws=99)


if __name__ == "__main__":
    unittest.main()

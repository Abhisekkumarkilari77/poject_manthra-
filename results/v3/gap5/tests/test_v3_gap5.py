import unittest
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shap_audit import holm, validate_pairs, ROOT
from src.explainability.reliability import consistency


from types import SimpleNamespace

from paired_replay import (
    RUNS,
    OUT,
    ADV,
    CONDITIONS,
    FEATURES,
    INPUT_SHA,
    sha,
    background_check,
    check_rows,
    digest,
)
from paired_metrics import overlaps, gaps
from paired_analysis import (
    COS,
    J3,
    RANK,
    GAP,
    check_alignment,
    check_lineage,
    check_size,
    collapse,
    completeness,
    verdict,
    tests as run_contrasts,
)
from src.explainability.reliability import deletion_fidelity


class ExplanationTests(unittest.TestCase):
    def test_holm_order_and_monotonicity(self):
        np.testing.assert_allclose(holm([0.05, 0.01, 0.011]), [0.05, 0.03, 0.03])

    def test_singleton(self):
        self.assertTrue(np.isnan(consistency([[1]], [[1]])))

    def test_parent_and_pair_integrity(self):
        base = ROOT / "results/tables"
        parents = pd.read_csv(ROOT / "results/v3/gap4/phase1/clean_cohort_counts.csv")
        parents = parents.set_index(["experiment", "seed"]).to_dict("index")
        scores = pd.read_csv(base / "shap_reliability.csv").query("condition_status == 'complete'")
        pairs = pd.read_csv(base / "shap_pair_manifest.csv")
        self.assertEqual(len(validate_pairs(pairs, scores, parents)), 18)
        with self.assertRaises(ValueError):
            validate_pairs(pairs, scores.iloc[:-1], parents)
        with self.assertRaises(ValueError):
            validate_pairs(pairs.iloc[1:], scores, parents)
        with self.assertRaises(ValueError):
            validate_pairs(pairs.assign(model_hash="old"), scores, parents)


class MatchedPairTests(unittest.TestCase):
    def test_effective_background_must_be_identical(self):
        bg = np.zeros((200, 6), dtype=np.float32)
        exp = SimpleNamespace(bg=bg, exp=SimpleNamespace(data=bg.copy()), bg_hash=sha(bg)[:16])
        background_check(exp, sha(bg))
        exp.exp.data[0, 2] = 1
        with self.assertRaises(ValueError):
            background_check(exp, sha(bg))

    def test_lineage(self):
        meta = dict(
            experiment="E1",
            seed=11,
            model_hash="forest",
            run_id="parent",
            feature_mapping_hash="ordered",
            bg_sha256="b" * 64,
            bg_hash="b" * 16,
        )
        z = pd.DataFrame([dict(**meta, comparison_bg_sha256="b" * 64)])
        meta.update(
            features=FEATURES,
            n_estimators=200,
            max_bg=200,
            data_mode="real",
            input_file_sha256=INPUT_SHA,
        )
        check_lineage(z, meta)
        for edit in [
            dict(features=FEATURES[::-1]),
            dict(n_estimators=100),
            dict(model_hash="changed"),
            dict(data_mode="synthetic"),
        ]:
            with self.assertRaises(ValueError):
                check_lineage(z, {**meta, **edit})
        with self.assertRaises(ValueError):
            check_lineage(z.assign(comparison_bg_sha256="c" * 64), meta)

    def test_join_by_id_not_position(self):
        raw = pd.DataFrame(
            dict(
                experiment="E1",
                seed=11,
                orig_flow_id=[8, 2],
                target_group_hash=["10", "11"],
                record_index=[5, 1],
                scored_input_sha256=["abc", "def"],
            )
        )
        z = raw.rename(columns={"scored_input_sha256": "comparison_input_sha256"}).iloc[::-1]
        check_alignment(z, raw)
        for edit in [
            dict(orig_flow_id=[8, 2]),
            dict(comparison_input_sha256=["abc", "def"]),
            dict(record_index=[1, 1]),
            dict(target_group_hash=["10", "11"]),
        ]:
            with self.assertRaises(ValueError):
                check_alignment(z.assign(**edit), raw)

    def test_clean_index_and_digest(self):
        clean = pd.DataFrame(np.arange(12, dtype=float).reshape(2, 6), columns=FEATURES)
        g = clean.assign(
            orig_flow_id=[0, 1],
            model_hash="match",
            target_group_hash=pd.util.hash_pandas_object(clean, index=False).astype(str),
            scored_input_sha256=[sha(x) for x in clean.to_numpy()],
        )
        check_rows(clean, np.ones(2), g, "match")
        for edit in [
            dict(orig_flow_id=[1, 0]),
            dict(scored_input_sha256="corrupt"),
            dict(flow_duration_s=np.inf),
            dict(orig_flow_id=[-1, 0]),
        ]:
            with self.assertRaises(ValueError):
                check_rows(clean, np.ones(2), g.assign(**edit), "match")

    def test_required_cells_and_flow_count(self):
        check_size(100, 100)
        for n, k in [(99, 99), (2400, 99), (99, 100)]:
            with self.assertRaises(ValueError):
                check_size(n, k)
        grid = pd.DataFrame(
            [
                dict(
                    experiment=e,
                    seed=s,
                    condition=c,
                    n_pairs=2400 if c == ADV else 200,
                    distinct_orig_flow_ids=200,
                )
                for e, s in RUNS
                for c in CONDITIONS
            ]
        )
        completeness(grid)
        with self.assertRaises(ValueError):
            completeness(grid.iloc[:-1])
        with self.assertRaises(ValueError):
            completeness(pd.concat([grid.iloc[:-1], grid.iloc[[0]]]))

    def test_jaccard_is_not_intersection_over_k(self):
        a = np.array([[6.0, 5, 4, 3, 2, 1]])
        b = np.array([[6.0, 5, 3, 4, 2, 1]])
        j, f = overlaps(a, b, 3)
        self.assertAlmostEqual(j[0], 0.5)
        self.assertAlmostEqual(f[0], 2 / 3)

    def test_per_flow_fidelity_matches_library(self):
        from sklearn.ensemble import RandomForestClassifier

        x = np.random.default_rng(3).normal(size=(24, 6)).astype("float32")
        rf = RandomForestClassifier(n_estimators=3, random_state=3).fit(x, x[:, 0] > 0)
        rng = np.random.default_rng(42)
        cols = np.array([rng.choice(6, 3, replace=False) for _ in x])
        bg = x.mean(axis=0)
        gap = gaps(rf, x, x, bg, cols)
        self.assertAlmostEqual(gap.mean(), deletion_fidelity(rf, x, x, bg)["fidelity_gap"])
        self.assertTrue(np.array_equal(gap, gaps(rf, x, x, bg, cols)))

    def test_repeated_ids_collapse_with_equal_seed_weight(self):
        observations = []
        for seed in [11, 22]:
            for name in CONDITIONS[1:]:
                for _ in range(12 if name == ADV else 1):
                    observations.append(
                        dict(
                            experiment="E1",
                            seed=seed,
                            orig_flow_id=80,
                            target_group_hash="group",
                            condition=name,
                            clean_fidelity_gap=0.05,
                            **{c: float(seed == 11) for c in (COS, J3, RANK, GAP)}
                        )
                    )
        x = pd.DataFrame(observations)
        grouped = collapse(x)
        self.assertEqual(len(grouped), 3)
        self.assertTrue(grouped[COS].eq(0.5).all())
        with self.assertRaises(ValueError):
            collapse(x[~((x.seed == 11) & (x.condition == "small_noise"))])

    def test_null_and_positive_fixtures(self):
        d = pd.DataFrame(
            [
                dict(
                    experiment=e,
                    orig_flow_id=i,
                    target_group_hash=str(i),
                    condition=c,
                    clean_fidelity_gap=0.8,
                    **{m: 0.8 for m in [COS, J3, RANK, GAP]}
                )
                for e in ["E1", "E3"]
                for i in range(101)
                for c in CONDITIONS[1:]
            ]
        )
        null = run_contrasts(d)
        self.assertTrue(null.p_holm.eq(1).all())
        self.assertEqual(verdict(null, null), "unsupported")
        d.loc[d.condition == ADV, COS] = 0.2
        positive = run_contrasts(d)
        self.assertEqual(verdict(positive, positive), "supported")
        self.assertEqual(verdict(positive, null), "inconclusive")

    def test_protected_file_digests(self):
        import json

        path = OUT / "manifests/before.json"
        self.assertTrue(path.exists())
        orig = json.loads(path.read_text())
        important = [k for k in orig if not k.startswith("results/")]
        self.assertEqual(len(important), 164)
        for name in important:
            self.assertEqual(digest(ROOT / name), orig[name], name)

    def test_completed_evidence(self):
        import json
        from paired_analysis import MEASURES, validate_one
        from paired_replay import records
        from src.evaluation.replay import sealed_runs

        runs = sealed_runs(ROOT)
        raw = records()
        actual = pd.read_csv(OUT / "phase3/shap_reliability_v3.csv")
        completeness(actual)
        self.assertEqual(actual.n_pairs.sum(), 18000)
        self.assertEqual(len(pd.read_csv(OUT / "phase3/shap_reliability_summary_v3.csv")), 24)
        self.assertTrue(np.isfinite(actual[MEASURES].to_numpy()).all())
        for key in RUNS:
            _, frame = validate_one(key, raw, runs[key])
            match = actual[(actual.experiment == key[0]) & (actual.seed == key[1])]
            observed = frame.groupby("condition")[MEASURES].mean()
            expected = match.set_index("condition").loc[observed.index, MEASURES]
            np.testing.assert_allclose(observed, expected, rtol=1e-7, atol=1e-10)
        self.assertTrue(np.allclose(actual[actual.condition == "clean_source"][COS], 1.0))
        flow = pd.read_csv(OUT / "phase4/flow_means.csv", dtype={"target_group_hash": str})
        self.assertEqual(flow.groupby("experiment").orig_flow_id.nunique().to_dict(),
                         raw.groupby("experiment").orig_flow_id.nunique().to_dict())
        outputs = []
        for grouped, name in ((False, "h5_statistical_results"), (True, "h5_group_sensitivity")):
            table = pd.read_csv(OUT / f"phase4/{name}.csv")
            outputs.append(table)
            observed = run_contrasts(flow, grouped)
            pd.testing.assert_frame_equal(observed, table, check_exact=False, atol=1e-10)
        record = json.loads((OUT / "phase4/verdict.json").read_text())
        self.assertEqual(record["outcome"], verdict(*outputs))
        self.assertEqual(record["protocol_sha256"], digest(OUT / "H5_PROTOCOL.md"))

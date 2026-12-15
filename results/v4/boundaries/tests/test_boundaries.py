"""Unit tests for QACS-IDS V4 methodological boundaries audit (results/v4/boundaries/)."""

from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd

from results.v3.common_v3_loader import snapshot_protected_files

BOUNDARIES_DIR = Path(__file__).resolve().parents[1]


class TestBoundariesArtifacts(unittest.TestCase):
    def test_run_inventory_all_18_runs(self) -> None:
        df = pd.read_csv(BOUNDARIES_DIR / "run_inventory.csv")
        self.assertEqual(len(df), 18)
        self.assertTrue((df["n_estimators"] == 200).all())
        self.assertTrue(df["split_group_disjoint"].all())
        self.assertEqual(df["target_cohort_digest"].nunique(), 4)
        self.assertEqual(set(zip(df["experiment"], df["seed"])), {(f"E{i}", s) for i in range(1, 7) for s in (11, 22, 42)})

    def test_coverage_matrix_e1_e3_verified_and_ton_unmeasured(self) -> None:
        df = pd.read_csv(BOUNDARIES_DIR / "coverage.csv")
        self.assertEqual(len(df), 90)
        g4 = df[df["study"] == "Gap4"]
        g5 = df[df["study"] == "Gap5"]
        self.assertEqual(len(g4), 18)
        self.assertEqual(len(g5), 72)
        self.assertTrue((g4[g4["experiment"].isin(["E1", "E3"])]["status"] == "verified").all())
        self.assertTrue((g4[g4["experiment"].isin(["E2", "E4", "E5", "E6"])]["status"] == "unmeasured").all())
        self.assertTrue((g5[g5["experiment"].isin(["E1", "E3"])]["status"] == "verified").all())
        self.assertTrue((g5[g5["experiment"].isin(["E2", "E4", "E5", "E6"])]["status"] == "unmeasured").all())
        self.assertEqual(int(g4[g4["status"] == "verified"]["observed_rows"].sum()), 14400)
        self.assertEqual(int(g5[g5["status"] == "verified"]["observed_rows"].sum()), 18000)

    def test_cohort_registry_and_grouped_sensitivity(self) -> None:
        coh = pd.read_csv(BOUNDARIES_DIR / "cohort_registry.csv")
        self.assertEqual(len(coh), 4)
        self.assertTrue((coh["independent_cohorts_n"] == 1).all())
        self.assertTrue((coh["independent_external_capture"] == False).all())  # noqa: E712
        cic_rows = coh[coh["dataset"] == "cic"]
        self.assertEqual(len(cic_rows), 2)
        self.assertTrue((cic_rows["shared_cic_6feat_groups_E3_E5"] == 19215).all())

        sens = pd.read_csv(BOUNDARIES_DIR / "grouped_sensitivity.csv")
        self.assertEqual(len(sens), 6)
        e1 = sens[sens["experiment"] == "E1"]
        e3 = sens[sens["experiment"] == "E3"]
        self.assertTrue((e1["unique_orig_flow_ids"] == 597).all())
        self.assertTrue((e1["unique_6feat_groups"] == 224).all())
        self.assertTrue((e3["unique_orig_flow_ids"] == 598).all())
        self.assertTrue((e3["unique_6feat_groups"] == 435).all())
        self.assertTrue((sens["independent_cohorts_n"] == 1).all())

    def test_invalid_input_audit_three_populations(self) -> None:
        aud = pd.read_csv(BOUNDARIES_DIR / "invalid_input_audit.csv")
        self.assertEqual(len(aud), 42)
        unmod = aud[aud["population"] == "unmodified_target_sample"]
        fixed = aud[aud["population"] == "fixed_software_test_cases"]
        arch = aud[aud["population"] == "gap4_v3_archive"]
        self.assertEqual(len(unmod), 18)
        self.assertEqual(len(fixed), 18)
        self.assertEqual(len(arch), 6)

        e3_unmod = unmod[unmod["experiment"] == "E3"]
        e5_unmod = unmod[unmod["experiment"] == "E5"]
        zero_unmod = unmod[unmod["experiment"].isin(["E1", "E2", "E4", "E6"])]
        self.assertTrue((e3_unmod["hard_invalid_rows"] == 7).all())
        self.assertTrue((e3_unmod["inspected_invalid_rows"] == 7).all())
        self.assertTrue((e5_unmod["hard_invalid_rows"] == 8).all())
        self.assertTrue((e5_unmod["inspected_invalid_rows"] == 8).all())
        self.assertTrue(zero_unmod["invalid_capture_rate"].isna().all())

        self.assertTrue((fixed["hard_invalid_rows"] == 3).all())
        self.assertTrue((fixed["inspected_invalid_rows"] == 3).all())
        self.assertTrue((fixed["missed_invalid_rows"] == 0).all())
        self.assertTrue((fixed["soft_only_rows"] == 1).all())

        self.assertTrue((arch["hard_invalid_rows"] == 0).all())
        self.assertTrue(arch["invalid_capture_rate"].isna().all())

    def test_protected_files_unchanged(self) -> None:
        snap = snapshot_protected_files()
        self.assertEqual(len(snap), 164)


if __name__ == "__main__":
    unittest.main()

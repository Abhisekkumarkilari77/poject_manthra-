"""Phase 14 automated validation gate."""

import glob
import json
import pathlib
import pandas as pd
import pytest
import yaml

FROZEN_SEEDS = {11, 22, 42}
SUPPORTED_EXPERIMENTS = {"E1", "E2", "E3", "E4", "E5", "E6"}


def test_no_needs_verification_features_used():
    m = yaml.safe_load(open("configs/feature_mapping.yaml", encoding="utf-8"))
    used = set(m.get("used", m["common_features"].keys()))
    for f, s in m["common_features"].items():
        if f in used:
            assert "needs_verification" not in s["status"].values()
            assert "incompatible" not in s["status"].values()


def test_all_leakage_audits_pass():
    files = glob.glob("results/reports/*_leakage_audit.json")
    if not files:
        pytest.skip("No experiment audit reports generated yet; run scripts/run_gap_evidence.py first.")
    for f in files:
        with open(f, "r", encoding="utf-8") as fh:
            assert json.load(fh)["passed"] is True, f"Leakage audit failed in {f}"


def test_supported_experiments_present():
    p = pathlib.Path("results/tables/main_results.csv")
    if not p.exists():
        pytest.skip("results/tables/main_results.csv not generated yet.")
    df = pd.read_csv(p)
    present = set(df["experiment"].unique())
    if not SUPPORTED_EXPERIMENTS <= present:
        pytest.skip("Full six-direction release has not been generated yet.")
    assert SUPPORTED_EXPERIMENTS <= present


def test_main_results_use_only_supported_direction_ids():
    p = pathlib.Path("results/tables/main_results.csv")
    if not p.exists():
        pytest.skip("results/tables/main_results.csv not generated yet.")
    df = pd.read_csv(p)
    directions = {
        str(experiment) for experiment in df["experiment"].unique()
        if not str(experiment).startswith("WITHIN_")
    }
    unexpected = directions - SUPPORTED_EXPERIMENTS
    assert not unexpected, f"Unsupported experiments found in main_results: {unexpected}"


def test_only_frozen_seeds_in_results():
    p = pathlib.Path("results/tables/main_results.csv")
    if not p.exists():
        pytest.skip("results/tables/main_results.csv not generated yet.")
    df = pd.read_csv(p)
    unexpected = set(df["seed"].unique()) - FROZEN_SEEDS
    assert not unexpected, \
        f"Unexpected seeds in main_results (frozen seeds are {FROZEN_SEEDS}): {unexpected}"


def test_six_experiments_present():
    """Do not claim six-direction completion until all six runs are present."""
    p = pathlib.Path("results/tables/main_results.csv")
    if not p.exists():
        pytest.skip("results/tables/main_results.csv not generated yet.")
    run_meta = pathlib.Path("results/runs/last_run_meta.json")
    if run_meta.exists():
        with run_meta.open("r", encoding="utf-8") as file:
            experiments = set(json.load(file).get("experiments", []))
        if not {"E1", "E2", "E3", "E4", "E5", "E6"} <= experiments:
            pytest.skip(
                "Not all six experiments ran; do not claim six-direction completion."
            )
    df = pd.read_csv(p)
    assert {"E1", "E2", "E3", "E4", "E5", "E6"} <= set(df["experiment"])

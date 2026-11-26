"""Phase 14 automated validation gate."""

import glob
import json
import pathlib
import pandas as pd
import pytest
import yaml

FROZEN_SEEDS = {11, 22, 42}
BLOCKED_EXPERIMENTS = {"E2", "E4", "E5", "E6"}
SUPPORTED_EXPERIMENTS = {"E1", "E3"}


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
    assert SUPPORTED_EXPERIMENTS <= present, \
        f"Supported experiments missing from main_results: {SUPPORTED_EXPERIMENTS - present}"


def test_blocked_experiments_absent_from_main_results():
    p = pathlib.Path("results/tables/main_results.csv")
    if not p.exists():
        pytest.skip("results/tables/main_results.csv not generated yet.")
    df = pd.read_csv(p)
    found = BLOCKED_EXPERIMENTS & set(df["experiment"].unique())
    assert not found, \
        f"Blocked experiments found in main_results (ToN-IoT unverified): {found}"


def test_only_frozen_seeds_in_results():
    p = pathlib.Path("results/tables/main_results.csv")
    if not p.exists():
        pytest.skip("results/tables/main_results.csv not generated yet.")
    df = pd.read_csv(p)
    unexpected = set(df["seed"].unique()) - FROZEN_SEEDS
    assert not unexpected, \
        f"Unexpected seeds in main_results (frozen seeds are {FROZEN_SEEDS}): {unexpected}"


def test_six_experiments_present():
    """Skip gracefully when only E1/E3 are available due to ToN-IoT block."""
    p = pathlib.Path("results/tables/main_results.csv")
    if not p.exists():
        pytest.skip("results/tables/main_results.csv not generated yet.")
    run_meta = pathlib.Path("results/runs/last_run_meta.json")
    if run_meta.exists():
        with run_meta.open("r", encoding="utf-8") as file:
            experiments = set(json.load(file).get("experiments", []))
        if not {"E1", "E2", "E3", "E4", "E5", "E6"} <= experiments:
            pytest.skip(
                "Not all six experiments ran: ToN-IoT is blocked or a subset was requested. "
                "Do not claim six-experiment completion until ToN-IoT archive is verified."
            )
    df = pd.read_csv(p)
    assert {"E1", "E2", "E3", "E4", "E5", "E6"} <= set(df["experiment"])

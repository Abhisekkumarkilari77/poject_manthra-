import pandas as pd
import pytest
import yaml

from src.xids import data

G = data.OUT / "gaps"
V2 = yaml.safe_load((data.ROOT / "configs/xids_gaps_v2.yaml").read_text(encoding="utf-8"))


def test_v2_config_has_required_keys():
    assert "safety_target_miss_rate" in V2["abstention_margin"]
    assert V2["abstention_margin"]["safety_target_miss_rate"] < 0.10  # stricter than the official limit


def test_margin_fixes_the_known_broken_run():
    """The margin policy must not break a limit where the original policy did, on the same locked test flows."""
    path = G / "abstention_margin.csv"
    if not path.exists():
        pytest.skip("run `python scripts/run_xids_gaps_v2.py margin` first")
    df = pd.read_csv(path)
    locked = df[df.eval_set == "locked_test"]
    orig = locked[locked.policy == "original"]
    margin = locked[locked.policy == "margin"]
    assert len(orig[orig.accepted & ~orig.limits_met]) >= 1  # the known failure is still visible in the original policy
    assert len(margin[margin.accepted & ~margin.limits_met]) == 0  # the margin fixes it
    for role in ("chosen_proposed", "chosen_baseline"):
        assert margin[margin.detector == role].accepted.sum() >= 5


def test_fast_risk_improves_within_dataset_runs():
    path = G / "cost_fast.csv"
    if not path.exists():
        pytest.skip("run `python scripts/run_xids_gaps_v2.py fast` first")
    df = pd.read_csv(path)
    within = df[df.experiment.isin(["E01", "E02"])]
    assert within.passed.all()  # all within-dataset runs pass with the fast score
    assert df.passed.sum() > 3  # more total passes than the original fused score (3 of 24)

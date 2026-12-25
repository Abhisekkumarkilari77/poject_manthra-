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


def test_g10_alarm_rate_counts_both_triggers():
    """Retraining follows a PSI or an ADWIN alarm. UNSW has PSI alarms only, so counting ADWIN alone would report none."""
    w = pd.read_csv(data.OUT / "drift_windows_unsw.csv")
    assert not w.adwin_alarm.any() and w.psi_alarm.any()
    g = pd.read_csv(data.OUT / "summary/gaps.csv").set_index("id")
    assert "PSI or ADWIN" in g.loc["G10", "result"] and g.loc["G10", "status"] == "Partly filled" and "Post-hoc" in g.loc["G10", "result"]


def test_fusion_uncertainty_g2_tried_and_did_not_pass():
    """Unlike G6, uncertainty alone does not fix G2: this records that honestly rather than hiding the attempt."""
    path = G / "fusion_uncertainty.csv"
    if not path.exists():
        pytest.skip("run `python scripts/run_xids_gaps_v2.py g2` first")
    df = pd.read_csv(path)
    assert len(df) == 24
    assert set(df.detector) == {"chosen_proposed", "chosen_baseline"}
    by_role = df.groupby("detector")[["better", "worse"]].sum()
    assert (by_role["better"] < 9).all()  # neither detector reaches the 9-of-12 pass mark this way either

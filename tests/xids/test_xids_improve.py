"""Rules of the G5, G6 and G11 study. Synthetic values only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import run_xids_improve as R  # noqa: E402

A = np.arange


def parts(**change):
    return {**dict(fit=A(0, 4), unlabelled=A(4, 6), calibration=A(6, 8), evaluation=A(8, 12)), **change}


def test_parts_that_share_rows_clusters_groups_or_holdout_fail():
    own, held = A(12), np.zeros(12, bool)
    R.check_parts(parts(), own, own, held)
    with pytest.raises(ValueError, match="row"):
        R.check_parts(parts(evaluation=A(3, 9)), own, own, held)
    twin = own.copy()
    twin[9] = 0
    with pytest.raises(ValueError, match="cluster"):
        R.check_parts(parts(), twin, own, held)
    with pytest.raises(ValueError, match="group"):
        R.check_parts(parts(), own, twin, held)
    held[1] = True
    with pytest.raises(ValueError, match="holdout"):
        R.check_parts(parts(), own, own, held)


def test_real_parts_are_clean_and_label_budgets_nested():
    r = R.target_rows("unsw", 11)
    assert {k: len(v) for k, v in r.items()} == R.CFG["partition"]["rows"]
    assert not R.is_holdout("unsw")[np.concatenate(list(r.values()))].any()
    assert (r["fit"][:250][:100] == R.target_rows("unsw", 11)["fit"][:100]).all()


def test_holdout_labels_cannot_be_used():
    held = np.flatnonzero(R.is_holdout("unsw"))[:5]
    with pytest.raises(ValueError):
        R.labelled("unsw", held)
    with pytest.raises(ValueError):
        R.AlignNet(R.NET, "control", 0.0, 1, 1).fit(R.data.flows("unsw")[held], np.full(5, -1), np.zeros(5))


def test_explanation_signals():
    s = R.explanation_signals([[0, 0, 0], [1, -1, 0], [2, 2, 2.0]])
    assert s.zero_strength.tolist() == [1, 0, 0] and s.strength.tolist() == [0, 2, 6]
    assert np.allclose(s.conflict, [0, 1, 0]) and np.allclose(s.spread, [0, np.log(2) / np.log(3), 1])
    with pytest.raises(ValueError):
        R.explanation_signals([[np.nan, 1]])


def test_wrong_number_of_features_fails():
    d = R.source_model("cic", 11, "lightgbm")
    with pytest.raises(Exception):
        d.margin(np.zeros((2, 12)))


def test_undefined_metrics_stay_undefined():
    m = R.flag_metrics([.1, .2], [False, False], .15)
    assert np.isnan(m["auroc"]) and np.isnan(m["error_recall"]) and m["reason"]


def test_flag_threshold_respects_limit_and_ties():
    s, w = np.array([1, 1, 2, 2, 3, 4, 5, 5.0]), np.array([0, 0, 0, 0, 0, 1, 1, 1], bool)
    assert R.flag_threshold(s, w, .2) == 3 and R.flag_threshold(s, w, .19) == 4
    assert R.flag_threshold(np.ones(4), np.array([0, 0, 1, 1], bool), .2) == np.inf


def test_budget_selection_is_exact_unique_and_repeatable():
    ids = np.random.default_rng(0).permutation(1003)
    for b in R.CFG["g6"]["budgets"]:
        k = R.select(np.zeros(1003), ids, b)
        assert len(k) == len(set(k)) == int(np.floor(b * 1003)) and (ids[k] == A(len(k))).all()


def test_selectors_with_labels_or_shap_are_refused():
    for s in ("oracle", "strength"):
        with pytest.raises(ValueError):
            R.risk_score(s, None, np.zeros(2), .5, None, 1)
    assert [R.deployable(s) for s in R.CFG["g6"]["selectors"]]


def test_network_without_extra_loss_equals_the_existing_one():
    from src.xids.robust import TunedNet
    p, rng = R.data.flows("unsw")[:600], np.random.default_rng(0)
    y, env = rng.integers(0, 2, 600), rng.integers(0, 4, 600)
    for method, lam in (("control", 0.0), ("vrex", 0.1)):
        a = R.AlignNet(R.NET, method, lam, 3, 2).fit(p, y, env)
        b = TunedNet(R.NET, (1, lam, 0, 0), 3, epochs=2).fit(p, y, env)
        assert np.allclose(a.margin(R.features(p)), b.margin(R.features(p)), atol=1e-5)
    c = R.AlignNet(R.NET, "coral", 0.0, 3, 2).fit(p, y, env, p)
    d = R.AlignNet(R.NET, "control", 0.0, 3, 2).fit(p, y, env)
    assert (c.margin(R.features(p)) == d.margin(R.features(p))).all()


def test_coral():
    import torch
    a = torch.randn(50, 4)
    assert float(R.coral(a, a)) == 0 and float(R.coral(a, 3 * a)) > 0 and float(R.coral(a[:1], a)) == 0


def test_every_candidate_has_its_control_with_the_same_labels():
    j = R.jobs("g11")
    assert len(j) == len(set(j)) == 168
    assert {v[:3] for v in j if v[3] != "control"} == {v[:3] for v in j if v[3] == "control"}


def test_files_are_never_overwritten_or_written_elsewhere(tmp_path):
    R.write("a/b.json", {"x": 1}, tmp_path)
    with pytest.raises(FileExistsError):
        R.write("a/b.json", {"x": 2}, tmp_path)
    with pytest.raises(PermissionError):
        R.write("../b.json", {}, tmp_path)


def test_changed_input_stops_the_study():
    with pytest.raises(RuntimeError):
        R.verify_inputs({"a": "1"}, {"a": "2"})


def test_failed_run_stays_visible(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "HERE", tmp_path)
    (tmp_path / "logs").mkdir()
    monkeypatch.setitem(vars(R), "g5", lambda job: 1 / 0)
    assert R.attempt("g5", ("x", 1))["status"] == "failed"
    out, rows = R.collect("g5", [("x", 1)])
    assert out == {} and rows.status.tolist() == ["missing or failed"]


def test_time_total_covers_every_step():
    f = ROOT / "results/xids/improve_v1/g6/timing_raw.csv"
    if not f.exists():
        pytest.skip("G6 has not run")
    t = pd.read_csv(f)
    assert np.allclose(t.total, t[["inference", "screening", "selection", "explanation", "output"]].sum(axis=1))
    assert (t[t.selector == "combined"].screening > 0).all()


def test_report_rules():
    import report_xids_improve as Q
    assert Q.gate("G5", "a", np.nan, .8, "")["status"] == "EXPLORATORY_UNSUPPORTED"
    assert Q.gate("G5", "a", .3, .2, "", least=False)["deficit"] == pytest.approx(.1)
    m = pd.DataFrame(dict(direction="w", labels=250, method=["control", "vrex", "vrex"], lam=[0, 1.0, .1], choice_score=[.9, .5, .5]))
    assert Q.chosen_lambda(m) == {("w", 250, "vrex"): .1}
    y, d, w = np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), np.array([1, 2, 0, 1])
    from sklearn.metrics import f1_score
    assert Q.macro(y, d, w) == pytest.approx(f1_score(y, d, sample_weight=w, average="macro"))
    t = pd.DataFrame(dict(direction="w", detector="d", seed=1, selector=["explain all"] * 3 + ["random"] * 3, budget=[1.0] * 3 + [.5] * 3, repeat=[0, 1, 2] * 2, total=[10, 10, 40, 5, 6, 5.0], flows=100))
    assert Q.savings(t).time_saving.item() == .5 and Q.savings(t).worst_repeat_saving.item() == pytest.approx(.4)

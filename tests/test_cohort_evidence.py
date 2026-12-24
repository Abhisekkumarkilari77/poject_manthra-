"""Regression tests for paired evidence and failure handling, using isolated fixtures."""

import json

import numpy as np
import pandas as pd
import pytest

from scripts import run_gap_evidence as runner
from src.data.feature_mapping import harmonise, load_mapping, resolve_common_features
from src.defense.selective_gate import compare_selective_methods, evaluate_selective
from src.evaluation.ablation import run_ablations
from src.evaluation.cohort_evidence import (
    check_shap_lineage, feature_log, feature_reports, identity_errors, sample_digest,
)
from src.evaluation.hypothesis_checks import evaluate_classification, evaluate_h4, evaluate_h5
from src.explainability.reliability import consistency
from src.explainability.shap_explainer import RFShap
from src.utils.io import load_yaml
from src.utils.leakage import DataSplit

POLICY = load_yaml("docs/hypotheses.yaml")


def test_observation_export_does_not_change_inputs():
    logged = dict(flow_duration_s=2, fwd_packets=3, bwd_packets=2,
                  total_packets=6, packet_rate=3, fwd_bwd_pkt_ratio=5)
    original = logged.copy()
    saved = feature_log(logged)
    assert logged == original
    assert json.loads(saved)["packet_rate"] == 2.5
    assert identity_errors(pd.DataFrame({"modified_features": [saved]})) == 0
    assert identity_errors(pd.DataFrame({"modified_features": [json.dumps(logged), "bad"]})) == 2


def test_zero_accepted_is_explicit():
    x = np.array([0, 1])
    row = evaluate_selective(x, x, x, np.ones(2, bool), 1.0)
    assert row["risk_status"] == "undefined_zero_accepted"
    assert row["n_accepted"] == 0 and np.isnan(row["selective_risk"])


def test_ablation_and_selective_masks_exclude_all_hard_invalid():
    hard = np.array([True, False, False, False])
    y = np.array([0, 0, 1, 1])
    x = np.array([0., .1, .2, .3])
    masks = {}
    rows, _ = run_ablations(x, x, x, hard, ~hard, DataSplit("sel", "source_val", None, y),
                            y, x, x, x, x, hard, masks=masks)
    arms = compare_selective_methods(y, x, x, x, hard, source_U=x, source_R=x,
                                     source_hard=hard, masks=masks)
    assert len(rows) == 40 and len(arms) == 9 and len(masks) == 49
    assert masks["rf_no_abstention"].all()
    assert len({row["fpr_all"] for row in rows + arms}) == 1
    for row in rows + arms:
        mask = masks[row["mask_id"]]
        assert mask.sum() == row["n_accepted"]
        if row["mask_id"] != "rf_no_abstention":
            assert not (mask & hard).any()
    assert np.array_equal(masks["A7_U_D_V_frozen"], masks["qacs_three_signal_0.8"])


@pytest.mark.parametrize("n", [0, 1])
def test_consistency_needs_a_neighbor(n):
    assert np.isnan(consistency(np.ones((n, 6)), np.ones((n, 6))))


def test_consistency_rejects_misaligned_explanations():
    with pytest.raises(ValueError, match="align"):
        consistency(np.ones((2, 6)), np.ones((1, 6)))


def test_shap_keeps_full_background():
    pytest.importorskip("shap")
    from sklearn.ensemble import RandomForestClassifier
    features = np.random.default_rng(9).normal(size=(240, 6))
    forest = RandomForestClassifier(n_estimators=2, random_state=7).fit(features, features[:, 0] > 0)
    explainer = RFShap(forest, features)
    assert len(explainer.exp.data) == 200
    assert explainer.phi(features[:3]).shape == (3, 6)


def sample_pair():
    mp = load_mapping()
    frames = {}
    values = [[2., 3.], [1., 3.], [1., 2.]]
    for ds in ("cic", "unsw"):
        keys = resolve_common_features(mp, ["cic", "unsw"])
        raw = pd.DataFrame({mp["common_features"][k]["columns"][ds]: v for k, v in zip(keys, values)})
        frames[ds] = harmonise(raw, ds, mp, keys)
        frames[ds].attrs["source_member_counts"] = {ds + ".csv": 2}
    manifest = dict(experiment="E1", seed=11, source="cic", target="unsw",
                    archive_hashes={ds: {"sha256": ds} for ds in frames})
    return frames["cic"], frames["unsw"], manifest, mp


def test_feature_reports_bind_member_counts_units_and_direction():
    a, b, m, mp = sample_pair()
    rows, shift = feature_reports(a, b, m, mp)
    assert len(rows) == len(shift) == 6
    assert rows[0]["source_scale"] == 1e-6 and rows[0]["target_scale"] == 1
    assert all(row["pair"] == "cic-unsw" and row["source_rows"] == 2 for row in rows)
    assert sample_digest(a, [0, 1]) != sample_digest(a.iloc[::-1], [1, 0])
    a.attrs["source_member_counts"] = {"wrong.csv": 1}
    with pytest.raises(ValueError, match="counts"):
        feature_reports(a, b, m, mp)


def test_wrong_mapping_and_unverified_role_are_rejected():
    a, b, m, mp = sample_pair()
    with pytest.raises(ValueError, match="six-feature"):
        feature_reports(a, b.iloc[:, ::-1], m, mp)
    with pytest.raises(ValueError, match="six-feature"):
        feature_reports(a, b, {**m, "target": "ton"}, mp)


def shap_tables():
    summaries, pairs = [], []
    for exp in ("E1", "E2", "E3", "E4", "E5", "E6"):
        for seed in (11, 22, 42):
            for condition in ("clean_source", "valid_adversarial"):
                meta = dict(experiment=exp, seed=seed, condition=condition, run_id=f"{exp}{seed}",
                            feature_mapping_hash="mapping", shap_config_hash="background",
                            model_hash=f"model_{exp}_{seed}", data_mode="real")
                summaries.append(dict(**meta, n_matched_pairs=100, condition_status="complete",
                                      fidelity_gap=.10, stability_cosine=1., stability_overlap=1.,
                                      stability_spearman=1., consistency_cosine=.50))
                pairs.extend(dict(**meta, pair_id=f"{exp}{seed}{condition}{i}",
                                  original_sample_id=i, validity_status="valid")
                             for i in range(100))
    return pd.DataFrame(summaries), pd.DataFrame(pairs)


@pytest.mark.parametrize("column", ["model_hash", "feature_mapping_hash", "run_id",
                                     "shap_config_hash", "data_mode"])
def test_mixed_shap_lineage_is_rejected_before_write(column, tmp_path, monkeypatch):
    s, p = shap_tables()
    p.loc[0, column] = "different"
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="lineage"):
        runner.publish_explanations(s.to_dict("records"), p.to_dict("records"), [], [], {6})
    assert not list(tmp_path.rglob("*.csv"))


def test_shap_counts_must_be_reproducible():
    s, p = shap_tables()
    with pytest.raises(ValueError, match="counts"):
        check_shap_lineage(s, p.iloc[1:])
    with pytest.raises(ValueError, match="Duplicate"):
        check_shap_lineage(s, pd.concat([p, p.iloc[:1]]))


def test_h5_requires_comparison_and_does_not_infer_support_from_presence():
    s, p = shap_tables()
    outcome, tests = evaluate_h5(s, p, POLICY)
    assert outcome["outcome"] == "not supported"
    assert len(tests) == 5 and all(row["p_value"] == 1 for row in tests)
    clean_only = lambda df: df[df.condition == "clean_source"]
    missing, tests = evaluate_h5(clean_only(s), clean_only(p), POLICY)
    assert missing["outcome"] == "inconclusive" and tests == []


def test_h1_requires_same_model_and_held_out_partition():
    s, _ = shap_tables()
    cross = s[s.condition == "clean_source"].copy()
    cross["source"] = cross.experiment.map({
        "E1": "cic", "E2": "cic", "E3": "unsw",
        "E4": "unsw", "E5": "ton", "E6": "ton",
    })
    cross["macro_f1"] = 0.5
    within = cross.assign(target=cross.source, partition="source_final_validation",
                          experiment="WITHIN_" + cross.experiment)
    def result(control):
        return evaluate_classification(pd.concat([cross, control]), None, None, POLICY)[0]["H1"]
    assert result(within)["p_value"] == 1
    assert result(within.assign(model_hash="other"))["outcome"] == "inconclusive"
    assert result(within.assign(partition="source_val"))["outcome"] == "inconclusive"


def test_h4_requires_measured_robustness_data():
    assert evaluate_h4(None, None, POLICY)[0]["outcome"] == "inconclusive"


def test_partial_condition_registry_is_explicit_and_never_counts_missing_pairs(tmp_path, monkeypatch):
    s, p = shap_tables()
    s = s[s.condition == "clean_source"].copy()
    p = p[p.condition == "clean_source"].copy()
    s = s.assign(source="cic", target="unsw", n_samples=100, invalid_pair_count=0,
                 source_cohort_sha256="s", target_cohort_sha256="t")
    for fn in ("plot_shap_reliability", "plot_shap_stability_by_condition", "plot_shap_fidelity_by_condition"):
        monkeypatch.setattr(runner, fn, lambda *args: None)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    dest = tmp_path / "results/tables"
    dest.mkdir(parents=True)
    runner.publish_explanations(s.to_dict("records"), p.to_dict("records"), [], [], {6})
    registry = pd.read_csv(dest / "shap_reliability.csv")
    missing = registry[registry.condition_status == "not_run"]
    assert len(missing) == len(pd.read_csv(dest / "shap_missing_conditions.csv")) == 54
    assert missing.n_matched_pairs.eq(0).all() and missing.fidelity_gap.isna().all()
    assert set(pd.read_csv(dest / "shap_reliability_summary.csv").condition) == {"clean_source"}
    check_shap_lineage(registry, p)
    registry.loc[missing.index[0], "stability_cosine"] = 0.8
    with pytest.raises(ValueError, match="Unmeasured"):
        check_shap_lineage(registry, p)


def test_h3_distinguishes_achieved_from_nominal_coverage():
    s, _ = shap_tables()
    cross = s[s.condition == "clean_source"].copy()
    cross["source"] = cross.experiment.map({
        "E1": "cic", "E2": "cic", "E3": "unsw",
        "E4": "unsw", "E5": "ton", "E6": "ton",
    })
    cross["macro_f1"] = .7
    base = cross.assign(method="rf_no_abstention", target_coverage=1.,
                        coverage=1., selective_risk=.4, fpr_accepted=.2)
    arms = [base.assign(method="qacs_three_signal", target_coverage=cov, coverage=.3,
                        selective_risk=.2, fpr_accepted=.1) for cov in (.7, .8, .9)]
    results, details = evaluate_classification(cross, None, pd.concat([base, *arms]), POLICY)
    assert "insufficient" in results["H3"]["outcome"]
    assert {r["n_pairs"] for r in details if r["id"] == "H3"} == {0}
    assert {r["n_pairs"] for r in details if r["id"] == "H3_exploratory"} == {18}

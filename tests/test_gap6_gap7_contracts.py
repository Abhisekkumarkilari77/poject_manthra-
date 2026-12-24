"""Read-only policy tests. All generated evidence uses pytest's temporary workspace."""

import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from scripts.make_tables import evaluate_h6
from scripts.run_gap_evidence import _merge_table
from src.data import preprocessing
from src.data.preprocessing import (
    inspect_split_bundle, qualified_split_paths, split_manifest,
)
from src.explainability.explanation_trigger import compare_strategies
from src.models.calibration import ProbCalibrator
from src.qacs import QACSConfig, QACSIDS
from src.utils import experiment_manifest as em
from src.utils.io import load_yaml
from src.utils.leakage import DataSplit, LeakageError
from src.utils.run_evidence import (
    complete_run, configured_forest, freeze_output, freeze_tables, verify_forest,
)


def test_actual_rf_yaml_and_saved_parameters_before_fit(tmp_path):
    config = load_yaml("configs/model_config.yaml")
    params = config["baselines"]["random_forest"]
    rf = configured_forest(config, 22)
    assert rf.random_state == 22
    assert all(rf.get_params()[k] == v for k, v in params.items())
    path = tmp_path / "run.json"
    row = {"model_parameters": rf.get_params()}
    path.write_text(json.dumps(row))
    verify_forest(rf, config, 22, path)
    row["model_parameters"]["n_estimators"] = 100
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="disagree"):
        verify_forest(rf, config, 22, path)
    for key in params:
        invalid = dict(params)
        del invalid[key]
        with pytest.raises(ValueError, match=key):
            configured_forest({"baselines": {"random_forest": invalid}}, 22)
    with pytest.raises(ValueError, match="random_forest"):
        configured_forest({"model": params}, 22)


@pytest.mark.parametrize("role", [
    "source_train", "source_final_validation", "source_fval", "target", "target_test",
])
@pytest.mark.parametrize("legacy", [False, True])
def test_never_calibrate_on_forbidden_roles(role, legacy):
    split = DataSplit("test", role, None, np.array([0, 1]))
    with pytest.raises(LeakageError):
        ProbCalibrator().fit([0.1, 0.8], split.y, split, legacy=legacy)


def test_legacy_requires_explicit_opt_in(monkeypatch):
    fake = Mock()
    monkeypatch.setattr("src.models.calibration.IsotonicRegression", fake)
    split = DataSplit("selection", "source_val", None, np.array([0, 1]))
    with pytest.raises(LeakageError):
        ProbCalibrator().fit([0.1, 0.8], split.y, split)
    fake.assert_not_called()
    ProbCalibrator().fit([0.1, 0.8], split.y, split, legacy=True)
    fake.return_value.fit.assert_called_once()


def fixture_bundle(directory):
    directory.mkdir()
    X = pd.DataFrame({"duration": [0.1, 0.2, 0.3, 0.4]})
    y = np.array([1, 0, 1, 0])
    paths = qualified_split_paths(directory, "E1_cic", 11)
    parts = {}
    for i, (role, path) in enumerate(paths.items()):
        if role == "preprocessor":
            path.write_bytes(b"fixture only")
            continue
        np.save(path, [i])
        parts[role] = DataSplit(role, role, None, y[[i]], X.iloc[[i]].reset_index(drop=True))
    return paths, X, y, parts


def test_four_way_writer_requires_qualified_source(tmp_path, monkeypatch):
    class FakePipeline:
        def __init__(self, _):
            self.inner = {"fixture": True}

        def fit(self, split):
            assert split.role == "source_train"
            return self

        def freeze(self):
            return self

        def transform(self, raw):
            return raw.to_numpy()

    monkeypatch.setattr(preprocessing, "FrozenPipeline", FakePipeline)
    X = pd.DataFrame({"f": np.arange(80)})
    y = np.arange(80) % 2
    with pytest.raises(ValueError, match="qualified"):
        preprocessing.build_source_four_way(X, y, ["f"], [], save_dir=tmp_path, tag="cic")
    _, *parts = preprocessing.build_source_four_way(
        X, y, ["f"], [], save_dir=tmp_path, tag="E1_cic", seed=11
    )
    splits = dict(zip(preprocessing.PARTITIONS, parts))
    _, bundle = inspect_split_bundle(tmp_path, "E1_cic", 11, X, y, splits)
    assert bundle["source_rows"] == 80
    assert len(bundle["files"]) == 5
    assert all(p.name.startswith("E1_cic_s11_4way_") for p in tmp_path.iterdir())


def test_logical_quarantine_and_cohort_binding(tmp_path):
    folder = tmp_path / "processed"
    paths, X, y, splits = fixture_bundle(folder)
    legacy = folder / "cic_s11_4way_train_idx.npy"
    legacy.write_bytes(paths["train"].read_bytes())
    with pytest.raises(ValueError, match="qualified"):
        inspect_split_bundle(folder, "cic", 11, X, y, splits)
    args = (folder, "E1_cic", 11, X, y, splits)
    _, bundle = inspect_split_bundle(*args)
    inspect_split_bundle(*args, expected=bundle)
    assert bundle["source_rows"] == 4
    assert bundle["files"]["preprocessor"]["fit_rows"] == 1
    with pytest.raises(ValueError, match="row count"):
        inspect_split_bundle(folder, "E1_cic", 11, X, y[:-1], splits)
    paths["preprocessor"].write_bytes(b"replacement")
    with pytest.raises(ValueError, match="digest"):
        inspect_split_bundle(*args, expected=bundle)
    np.save(paths["selection"], [0])
    with pytest.raises(ValueError, match="partition"):
        inspect_split_bundle(*args)
    assert legacy.read_bytes() == paths["train"].read_bytes()


def test_run_sealed_after_checks_and_survives_release_rebuild(tmp_path, monkeypatch):
    monkeypatch.setattr(em, "MANIFEST_ROOT", tmp_path / "manifests")
    monkeypatch.setattr(em, "git_commit_hash", lambda: "example")
    run = tmp_path / "run"
    run.mkdir()
    paths, X, y, splits = fixture_bundle(run / "processed")
    _, identity = inspect_split_bundle(run / "processed", "E1_cic", 11, X, y, splits)
    rf = run / "rf.joblib"
    rf.write_bytes(b"fixture")
    config = {"split": identity, "nested": {"missing": np.nan, "choices": (2, 3)}}
    split = split_manifest("E1_cic", 11, splits)
    split["bundle"] = identity
    m = em.create_manifest("E1", 11, "cic", "unsw", em._hash_file(rf), "a" * 64,
                           {"cic": {"sha256": "c" * 64}}, {}, {}, {}, split, config)
    m["run_directory"] = "run"
    em.update_status(m, "running")
    path = em.save_manifest(m)
    em.register_output(m, "model_rf", rf, run_dir=run)
    for key, file in paths.items():
        em.register_output(m, "partition_" + key, file, run_dir=run)
    required = {"main_results", "model_rf", "leakage_audit"}
    with pytest.raises(ValueError, match="Missing requested"):
        complete_run(m, tmp_path, required)
    assert json.loads(path.read_text())["status"] == "running"
    freeze_tables(m, run, {"main_row": {"experiment": "E1", "seed": 11, "score": 0.7}}, {7})
    shared = tmp_path / "leakage.json"
    shared.write_text('{"passed":true}')
    freeze_output(m, run, "leakage_audit", shared)
    complete_run(m, tmp_path, required)
    saved = json.loads(path.read_text())
    assert saved["status"] == "completed"
    payload = json.dumps(saved["run_config"], sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert hashlib.sha256(payload.encode()).hexdigest() == saved["configuration_hash"]
    assert saved["run_config"]["nested"]["missing"] is None
    shared.write_text('{"passed":false}')
    release = tmp_path / "release.csv"
    original = path.read_bytes()
    records = pd.read_csv(run / saved["output_paths"]["main_results"]).to_dict("records")
    for _ in range(2):
        merged = _merge_table(release, records, ["experiment", "seed"])
        assert len(merged) == 1
        assert em.verify_outputs(saved, tmp_path) == []
    _merge_table(release, [dict(records[0], score=0.6, run_id="next")], ["experiment", "seed"])
    assert em.verify_outputs(saved, tmp_path) == []
    assert path.read_bytes() == original
    with pytest.raises(FileExistsError):
        em.save_manifest(saved)
    (run / saved["output_paths"]["main_results"]).write_text("corrupt")
    assert any("main_results" in e for e in em.verify_outputs(saved, tmp_path))
    saved["run_config"]["nested"]["choices"] = [0]
    assert any("run_config" in e for e in em.validate_manifest(saved))


def test_timed_decisions_explain_referrals_and_additional_high_risk_rows(tmp_path):
    raw = pd.DataFrame({"risk": [0.1, 0.5, 0.9, 0.1], "hard": [0, 0, 0, 1]})
    X = raw.to_numpy()
    system = QACSIDS(
        SimpleNamespace(transform=lambda frame: frame.to_numpy()),
        SimpleNamespace(predict_proba=lambda x: np.column_stack((1 - x[:, 0], x[:, 0]))),
        None, lambda p: p, SimpleNamespace(score=lambda x: np.zeros(len(x))),
        SimpleNamespace(score=lambda df: (np.zeros(len(df)), df.hard.to_numpy(bool))),
        QACSConfig(weights=(1, 0, 0), tau=0.8, tau_e=0.3),
    )
    system.decide = Mock(wraps=system.decide)
    shap = SimpleNamespace(bg=np.zeros((1, 2)), phi_safe=lambda x: (x.copy(), "ok"))
    result = compare_strategies(system, shap, raw, X, tau_e=0.3, seed=11)
    assert system.decide.call_count == 1 + 3 * len(raw)
    rows = pd.DataFrame(result["flow_rows"])
    masks = rows.pivot(index="sample_id", columns="explanation_method", values="explained")
    assert masks.event_triggered.tolist() == [False, False, True, True]
    assert masks.risk_triggered.tolist() == [False, True, True, True]
    assert result["inspect_captured_by_risk_trigger"] == 1
    assert result["risk_triggered"]["n_flagged"] == 2
    assert result["risk_triggered"]["flagged_ids_sha256"] == result["always_on"]["flagged_ids_sha256"]
    assert sorted(rows.strategy_order.unique()) == [0, 1, 2]
    methods = ["always_on", "risk_triggered", "event_triggered"]
    order = sorted(methods, key=lambda key: result[key]["strategy_order"])
    assert order == np.random.default_rng(11).permutation(methods).tolist()
    m = dict(experiment="unknown", seed=11, run_id="fixture", output_paths={}, output_hashes={})
    records = {
        "main_row": dict(experiment="unknown", seed=11),
        "xai_lat_rows": [dict(result[k], strategy=k, experiment="unknown", seed=11)
                         for k in methods],
        "xai_latency_flow_rows": result["flow_rows"],
    }
    freeze_tables(m, tmp_path, records, {6})
    assert "xai_latency_flows" in m["output_hashes"]
    records["xai_latency_flow_rows"].pop()
    with pytest.raises(ValueError, match="timing samples"):
        freeze_tables(m, tmp_path, records, {6})


def h6_fixture():
    return pd.DataFrame([
        dict(experiment=e, seed=seed, strategy=method, data_mode="real", run_id=f"{e}-{seed}",
             flagged_ids_sha256="f" * 64, n_flagged=2, n_flagged_explained=2, n_flows=10,
             flagged_fidelity_gap=0.2, shap_time_s=cost, total_latency_ms_per_flow=cost)
        for e in ("E1", "E2", "E3", "E4", "E5", "E6") for seed in (11, 22, 42)
        for method, cost in (("always_on", 10.), ("risk_triggered", 7.))
    ])


@pytest.mark.parametrize("field,value", [
    ("total_latency_ms_per_flow", 11.), ("shap_time_s", 11.),
    ("flagged_fidelity_gap", 0.17), ("flagged_fidelity_gap", np.nan),
    ("n_flagged_explained", 1), ("flagged_ids_sha256", "e" * 64),
    ("data_mode", "synthetic"), ("run_id", "unrelated"),
])
def test_h6_requires_both_costs_and_matched_quality(field, value):
    policy = load_yaml("docs/hypotheses.yaml")["H6"]
    data = h6_fixture()
    assert evaluate_h6(data, policy)["outcome"] == "supported"
    data.loc[1, field] = value
    assert evaluate_h6(data, policy)["outcome"] != "supported"


def test_historical_latency_cannot_establish_h6():
    policy = load_yaml("docs/hypotheses.yaml")["H6"]
    data = h6_fixture().drop(columns=["flagged_fidelity_gap"])
    assert evaluate_h6(data, policy)["outcome"] != "supported"

"""Tests for per-flow latency percentile computation (Gap 6)."""

import numpy as np
import pytest
import pandas as pd
from types import SimpleNamespace

from src.qacs import QACSIDS
from src.defense.uncertainty import uncertainty
from src.evaluation.latency_profiler import LatencyProfiler, PeakRSSSampler
from src.explainability.explanation_trigger import compare_strategies


def _fill_profiler(n: int = 200, seed: int = 0) -> LatencyProfiler:
    rng = np.random.default_rng(seed)
    prof = LatencyProfiler("E1", 11, "always_on")
    for i in range(n):
        prof.record(
            sample_id=i,
            inference_ms=float(rng.uniform(0.5, 2.0)),
            risk_ms=float(rng.uniform(0.1, 0.5)),
            shap_ms=float(rng.uniform(1.0, 10.0)),
            explained=True,
            peak_mb=float(rng.uniform(1.0, 5.0)),
        )
    return prof


def test_percentiles_computed_from_individual_samples():
    prof = _fill_profiler(200)
    stats = prof.percentiles()
    assert "p50_ms" in stats
    assert "p95_ms" in stats
    assert "p99_ms" in stats
    assert stats["n_flows"] == 200


def test_p95_geq_p50():
    prof = _fill_profiler(200)
    stats = prof.percentiles()
    assert stats["p95_ms"] >= stats["p50_ms"]


def test_p99_geq_p95():
    prof = _fill_profiler(200)
    stats = prof.percentiles()
    assert stats["p99_ms"] >= stats["p95_ms"]


def test_empty_profiler_returns_nan():
    prof = LatencyProfiler("E1", 11, "risk_triggered")
    stats = prof.percentiles()
    assert np.isnan(stats["p50_ms"])
    assert np.isnan(stats["p95_ms"])
    assert np.isnan(stats["p99_ms"])


def test_pct_explained_correct():
    prof = LatencyProfiler("E1", 11, "risk_triggered")
    for i in range(10):
        prof.record(i, 1.0, 0.1, 5.0 if i < 3 else 0.0, explained=(i < 3), peak_mb=1.0)
    stats = prof.percentiles()
    assert abs(stats["pct_explained"] - 0.3) < 1e-6


def test_rows_contain_all_required_fields():
    prof = _fill_profiler(5)
    rows = prof.rows()
    assert len(rows) == 5
    required = {
        "experiment", "seed", "sample_id", "explanation_method",
        "model_inference_ms", "risk_calculation_ms", "shap_computation_ms",
        "total_latency_ms", "explained", "peak_memory_mb",
        "memory_measurement",
    }
    for row in rows:
        assert required <= set(row.keys())


def test_total_latency_is_sum_of_components():
    prof = LatencyProfiler("E1", 11, "always_on")
    prof.record(0, inference_ms=1.0, risk_ms=0.5, shap_ms=3.0, explained=True, peak_mb=2.0)
    row = prof.rows()[0]
    assert abs(row["total_latency_ms"] - 4.5) < 1e-9
    assert row["memory_measurement"] == "sampled_process_rss"


def test_peak_rss_sampler_records_process_memory():
    with PeakRSSSampler(interval_s=0.001) as memory:
        _ = bytearray(1024 * 1024)
    assert memory.peak_mb > 0


def test_strategy_comparison_returns_actual_per_flow_records():
    class _Pipeline:
        def transform(self, frame):
            return frame[["a", "b"]].to_numpy(dtype=float)

    class _Classifier:
        def predict_proba(self, values):
            p = 1 / (1 + np.exp(-values[:, 0]))
            return np.column_stack([1 - p, p])

    class _Domain:
        def score(self, values):
            return np.zeros(len(values))

    class _Validator:
        def score(self, frame):
            return np.zeros(len(frame)), np.zeros(len(frame), dtype=bool)

    class _System(QACSIDS):
        def __init__(self):
            self.pre = _Pipeline()
            self.clf = _Classifier()
            self.cal = None
            self.unc = uncertainty
            self.dom = _Domain()
            self.val = _Validator()
            self.cfg = SimpleNamespace(threshold=0.5, tau=1.0, tau_e=-1.0)

        @staticmethod
        def risk(U, D, V):
            return U + D + V

    class _Explainer:
        bg = np.zeros((5, 2), dtype=float)

        @staticmethod
        def phi_safe(values):
            return np.asarray(values, dtype=float), None

    raw = pd.DataFrame({"a": [-1.0, 0.0, 1.0], "b": [0.2, 0.4, 0.6]})
    X = raw[["a", "b"]].to_numpy()
    result = compare_strategies(
        _System(), _Explainer(), raw, X, tau_e=-1.0,
        experiment="E1", seed=11, sample_ids=[101, 205, 309],
    )
    rows = result["flow_rows"]
    assert len(rows) == 3 * 3
    for strategy in ("always_on", "risk_triggered", "event_triggered"):
        strategy_rows = [r for r in rows if r["explanation_method"] == strategy]
        assert {r["sample_id"] for r in strategy_rows} == {101, 205, 309}
        assert result[strategy]["n_flows"] == 3
        assert result[strategy]["latency_p99_ms"] >= result[strategy]["latency_p95_ms"]
        for row in strategy_rows:
            assert row["total_latency_ms"] == pytest.approx(
                row["model_inference_ms"]
                + row["risk_calculation_ms"]
                + row["shap_computation_ms"]
            )

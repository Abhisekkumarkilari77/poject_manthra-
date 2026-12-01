"""Tests for per-flow latency percentile computation (Gap 6)."""

import numpy as np
import pytest

from src.evaluation.latency_profiler import LatencyProfiler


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
    }
    for row in rows:
        assert required <= set(row.keys())


def test_total_latency_is_sum_of_components():
    prof = LatencyProfiler("E1", 11, "always_on")
    prof.record(0, inference_ms=1.0, risk_ms=0.5, shap_ms=3.0, explained=True, peak_mb=2.0)
    row = prof.rows()[0]
    assert abs(row["total_latency_ms"] - 4.5) < 1e-9

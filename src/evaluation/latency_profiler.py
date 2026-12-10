"""Per-flow latency profiler for Gap 6 XAI strategy comparison.

Records individual inference, risk-calculation, and SHAP timing per flow.
P50/P95/P99 are computed from the raw per-flow sample array, not from averages.
"""

from __future__ import annotations

import time
import os
import threading
from dataclasses import dataclass, asdict

import numpy as np
import psutil


@dataclass
class FlowTiming:
    experiment: str
    seed: int
    sample_id: int
    explanation_method: str
    model_inference_ms: float
    risk_calculation_ms: float
    shap_computation_ms: float
    total_latency_ms: float
    explained: bool
    peak_memory_mb: float
    memory_measurement: str

    def to_dict(self) -> dict:
        return asdict(self)


class LatencyProfiler:
    """Collect per-flow timings and compute percentile statistics."""

    def __init__(self, experiment: str, seed: int, method: str):
        self.experiment = experiment
        self.seed = seed
        self.method = method
        self._records: list[FlowTiming] = []

    def record(
        self,
        sample_id: int,
        inference_ms: float,
        risk_ms: float,
        shap_ms: float,
        explained: bool,
        peak_mb: float,
        memory_measurement: str = "sampled_process_rss",
    ) -> None:
        total = inference_ms + risk_ms + shap_ms
        self._records.append(FlowTiming(
            experiment=self.experiment,
            seed=self.seed,
            sample_id=sample_id,
            explanation_method=self.method,
            model_inference_ms=inference_ms,
            risk_calculation_ms=risk_ms,
            shap_computation_ms=shap_ms,
            total_latency_ms=total,
            explained=explained,
            peak_memory_mb=peak_mb,
            memory_measurement=memory_measurement,
        ))

    def rows(self) -> list[dict]:
        return [r.to_dict() for r in self._records]

    def percentiles(self) -> dict:
        """Compute P50/P95/P99 from individual per-flow total_latency_ms samples."""
        if not self._records:
            return {"p50_ms": float("nan"), "p95_ms": float("nan"), "p99_ms": float("nan")}
        totals = np.array([r.total_latency_ms for r in self._records])
        return {
            "p50_ms": float(np.percentile(totals, 50)),
            "p95_ms": float(np.percentile(totals, 95)),
            "p99_ms": float(np.percentile(totals, 99)),
            "mean_ms": float(totals.mean()),
            "std_ms": float(totals.std(ddof=1)) if len(totals) > 1 else 0.0,
            "n_flows": len(totals),
            "pct_explained": float(sum(r.explained for r in self._records) / max(len(self._records), 1)),
        }


def time_inference(system, raw_df, sample_id: int) -> tuple[float, float, dict]:
    """Time model inference and risk calculation separately. Returns (inf_ms, risk_ms, dec)."""
    # Inference only (preprocessing + RF predict_proba + calibration)
    t0 = time.perf_counter()
    X = system.pre.transform(raw_df)
    p_raw = system.clf.predict_proba(X)[:, 1]
    p = system.cal.predict(p_raw) if system.cal is not None else p_raw
    inf_ms = (time.perf_counter() - t0) * 1000.0

    # Risk calculation (U, D, V, R, accept)
    t1 = time.perf_counter()
    from src.defense.uncertainty import uncertainty
    U = uncertainty(p)
    D = system.dom.score(X)
    V, hard = system.val.score(raw_df)
    R = system.risk(U, D, V)
    accept = (R <= system.cfg.tau) & (~hard)
    label = (p >= system.cfg.threshold).astype(int)
    risk_ms = (time.perf_counter() - t1) * 1000.0

    dec = {"p": p, "U": U, "D": D, "V": V, "R": R,
           "hard_invalid": hard, "accept": accept, "label": label}
    return inf_ms, risk_ms, dec


class PeakRSSSampler:
    """Sample process resident memory during an operation."""

    def __init__(self, interval_s: float = 0.001):
        if interval_s <= 0:
            raise ValueError("RSS sampling interval must be positive")
        self._process = psutil.Process(os.getpid())
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._peak_bytes = 0
        self._sampling_error = None
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        try:
            while not self._stop.wait(self._interval_s):
                self._peak_bytes = max(
                    self._peak_bytes, self._process.memory_info().rss
                )
        except psutil.Error as exc:
            self._sampling_error = exc
            self._stop.set()

    def __enter__(self):
        self._peak_bytes = self._process.memory_info().rss
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._stop.set()
        self._thread.join()
        self._peak_bytes = max(
            self._peak_bytes, self._process.memory_info().rss
        )
        if self._sampling_error is not None and exc_type is None:
            raise RuntimeError("Unable to sample process RSS during SHAP") from self._sampling_error

    @property
    def peak_mb(self) -> float:
        return float(self._peak_bytes / 1e6)


def time_shap(shap_exp, X_single: np.ndarray) -> tuple[float, float, object]:
    """Time single-sample SHAP and return sampled process-RSS peak in MiB."""
    with PeakRSSSampler() as memory:
        t0 = time.perf_counter()
        phi = shap_exp.phi(X_single)
        shap_ms = (time.perf_counter() - t0) * 1000.0
    return shap_ms, memory.peak_mb, phi

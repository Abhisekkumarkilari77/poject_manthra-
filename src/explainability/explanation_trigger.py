"""Risk-triggered lightweight SHAP explanation strategy (Gap 6)."""

import hashlib
import json
import time
import numpy as np
from src.explainability.reliability import deletion_fidelity
from src.evaluation.latency_profiler import (
    LatencyProfiler,
    PeakRSSSampler,
    time_inference,
)
from src.utils.leakage import DataSplit, require_source


def choose_tau_e(
    R_val: np.ndarray, hard_val: np.ndarray, s_val: DataSplit, budget: float = 0.2
) -> float:
    """Select explanation trigger threshold tau_e on SOURCE VALIDATION for target budget."""
    require_source(s_val, "explanation_trigger_selection")
    R_eff = np.where(hard_val, np.inf, R_val)
    finite = R_eff[np.isfinite(R_eff)]
    if len(finite) == 0:
        return 0.5
    return float(np.quantile(finite, max(0.0, min(1.0, 1.0 - budget))))


def _measure_shap_subset(shap_exp, X_sub: np.ndarray) -> tuple[float, float, np.ndarray | None]:
    if len(X_sub) == 0:
        return 0.0, 0.0, None
    with PeakRSSSampler() as memory:
        t0 = time.perf_counter()
        phi = shap_exp.phi(X_sub)
        dt = time.perf_counter() - t0
    return float(dt), memory.peak_mb, phi


def _per_flow_latency_stats(per_flow_ms: list[float]) -> dict:
    """Compute P50/P95/P99 from individual per-flow timing samples."""
    if not per_flow_ms:
        return {"latency_p50_ms": float("nan"),
                "latency_p95_ms": float("nan"),
                "latency_p99_ms": float("nan")}
    arr = np.array(per_flow_ms)
    return {
        "latency_p50_ms": float(np.percentile(arr, 50)),
        "latency_p95_ms": float(np.percentile(arr, 95)),
        "latency_p99_ms": float(np.percentile(arr, 99)),
    }


def compare_strategies(
    system,
    shap_exp,
    raw_df,
    X: np.ndarray,
    tau_e: float,
    k_del: int = 3,
    seed: int = 42,
    experiment: str = "unknown",
    sample_ids: list[int] | None = None,
) -> dict:
    """Benchmark always-on, risk-triggered, and event-triggered SHAP strategies.

    Per-flow latency is measured individually so P50/P95/P99 are computed
    from actual sample distributions, not from aggregate averages.
    """
    if len(raw_df) != len(X):
        raise ValueError("raw_df and X must contain the same number of rows")
    if len(X) == 0:
        raise ValueError("At least one sample is required for XAI timing")
    if sample_ids is not None and len(sample_ids) != len(X):
        raise ValueError("sample_ids must align with X")
    if sample_ids is None:
        sample_ids = list(range(len(X)))

    if len(set(sample_ids)) != len(X):
        raise ValueError("Duplicate timing sample IDs")
    if tau_e != system.cfg.tau_e:
        raise ValueError("Use the deployed explanation threshold for profiling")

    # Warm up without counting either operation.
    time_inference(system, raw_df.iloc[[0]], 0)
    shap_exp.phi_safe(X[:1])
    bg_mean = shap_exp.bg.mean(axis=0)
    result = {}
    flow_rows = []
    strategy_total_s = {}
    strategies = ["always_on", "risk_triggered", "event_triggered"]
    np.random.default_rng(seed).shuffle(strategies)
    reference_inspected = None
    for position, strategy in enumerate(strategies):
        print(f"{experiment} s{seed} measuring {strategy} on {len(X)} rows", flush=True)
        inspected = []
        requested = []
        profiler = LatencyProfiler(experiment, seed, strategy)
        phi_by_index: dict[int, np.ndarray] = {}
        shap_total_ms = 0.0
        for i in range(len(X)):
            phi_i = None
            with PeakRSSSampler() as memory:
                inference_ms, risk_ms, decision = time_inference(
                    system, raw_df.iloc[[i]], i
                )
                # The event policy only explains referrals. The deployed risk
                # policy also explains accepted rows above the explanation cutoff.
                inspect = not bool(decision["accept"][0])
                explain = {
                    "always_on": True,
                    "event_triggered": inspect,
                    "risk_triggered": bool(decision["explain"][0]),
                }[strategy]
                inspected.append(inspect)
                requested.append(explain)
                shap_ms = 0.0
                if explain:
                    start = time.perf_counter()
                    phi_i, _ = shap_exp.phi_safe(X[i:i + 1])
                    shap_ms = (time.perf_counter() - start) * 1000.0
            peak_mb = memory.peak_mb
            if explain:
                shap_total_ms += shap_ms
                if phi_i is not None:
                    phi_by_index[i] = np.asarray(phi_i[0])
            profiler.record(
                sample_id=int(sample_ids[i]),
                inference_ms=inference_ms,
                risk_ms=risk_ms,
                shap_ms=shap_ms,
                explained=bool(explain and phi_i is not None),
                peak_mb=peak_mb,
            )

        if reference_inspected is None:
            reference_inspected = inspected
        elif inspected != reference_inspected:
            raise RuntimeError("Inspection decisions changed across profiling strategies")
        raw_rows = profiler.rows()
        for i, row in enumerate(raw_rows):
            row.update(inspected=inspected[i], explanation_requested=requested[i],
                       strategy_order=position)
        flow_rows.extend(raw_rows)
        flagged = np.flatnonzero(inspected).tolist()
        captured = [i for i in flagged if i in phi_by_index]
        # Compare the same flagged IDs, order, background and random deletions.
        # An incomplete capture cannot establish fidelity on the whole cohort.
        flagged_fidelity = float("nan")
        if flagged and captured == flagged:
            flagged_fidelity = deletion_fidelity(
                system.clf, X[flagged], np.stack([phi_by_index[i] for i in flagged]),
                bg_mean, k=k_del, seed=seed,
            )["fidelity_gap"]
        stats = profiler.percentiles()
        explained_indices = sorted(phi_by_index)
        fidelity = float("nan")
        if explained_indices:
            fidelity = deletion_fidelity(
                system.clf,
                X[explained_indices],
                np.stack([phi_by_index[i] for i in explained_indices]),
                bg_mean,
                k=k_del,
                seed=seed,
            )["fidelity_gap"]
        strategy_total_s[strategy] = sum(
            row["total_latency_ms"] for row in raw_rows
        ) / 1000.0
        result[strategy] = {
            "shap_time_s": float(shap_total_ms / 1000.0),
            "total_latency_ms_per_flow": float(stats.get("mean_ms", float("nan"))),
            "latency_std_ms": float(stats.get("std_ms", float("nan"))),
            "pct_explained": float(stats.get("pct_explained", 0.0)),
            "peak_mem_mb": float(max((r["peak_memory_mb"] for r in raw_rows), default=0.0)),
            "fidelity_gap": float(fidelity),
            "flagged_fidelity_gap": float(flagged_fidelity),
            "flagged_ids_sha256": hashlib.sha256(
                json.dumps([int(sample_ids[i]) for i in flagged]).encode()
            ).hexdigest(),
            "n_flagged": len(flagged),
            "n_flagged_explained": len(captured),
            "strategy_order": position,
            "latency_p50_ms": float(stats.get("p50_ms", float("nan"))),
            "latency_p95_ms": float(stats.get("p95_ms", float("nan"))),
            "latency_p99_ms": float(stats.get("p99_ms", float("nan"))),
            "n_flows": int(stats.get("n_flows", 0)),
            "mean_inference_ms": float(np.mean([r["model_inference_ms"] for r in raw_rows])),
            "mean_risk_ms": float(np.mean([r["risk_calculation_ms"] for r in raw_rows])),
            "mean_shap_ms_per_flow": float(np.mean([r["shap_computation_ms"] for r in raw_rows])),
        }

    for row in flow_rows:
        row["experiment"] = experiment
        row["sample_id"] = int(row["sample_id"])
    result["flow_rows"] = flow_rows
    risk = result["risk_triggered"]
    result["inspect_captured_by_risk_trigger"] = (
        risk["n_flagged_explained"] / risk["n_flagged"] if risk["n_flagged"] else float("nan")
    )
    result["speedup_vs_always_on"] = float(
        strategy_total_s["always_on"] / max(strategy_total_s["risk_triggered"], 1e-9)
    )
    return result

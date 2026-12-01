"""Risk-triggered lightweight SHAP explanation strategy (Gap 6)."""

import time
import tracemalloc
import numpy as np
from src.explainability.reliability import deletion_fidelity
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
    tracemalloc.start()
    t0 = time.perf_counter()
    phi = shap_exp.phi(X_sub)
    dt = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return float(dt), float(peak / 1e6), phi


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
) -> dict:
    """Benchmark always-on, risk-triggered, and event-triggered SHAP strategies.

    Per-flow latency is measured individually so P50/P95/P99 are computed
    from actual sample distributions, not from aggregate averages.
    """
    t_inf0 = time.perf_counter()
    d = system.decide(raw_df)
    inf_time = time.perf_counter() - t_inf0

    n = max(len(X), 1)
    inf_ms_per_flow = 1000.0 * inf_time / n
    bg_mean = shap_exp.bg.mean(axis=0)
    out = {"inference_only_time_s": float(inf_time)}

    # 1. Always-on: measure per-flow SHAP time individually
    per_flow_always: list[float] = []
    phi_rows_all = []
    for i in range(len(X)):
        t0 = time.perf_counter()
        phi_i, err = shap_exp.phi_safe(X[i:i+1])
        shap_ms_i = (time.perf_counter() - t0) * 1000.0
        per_flow_always.append(inf_ms_per_flow + shap_ms_i)
        if phi_i is not None:
            phi_rows_all.append(phi_i[0])
    phi_all = np.stack(phi_rows_all) if phi_rows_all else None
    dt_all = sum(per_flow_always) / 1000.0
    tracemalloc.start()
    if phi_all is not None:
        _ = shap_exp.phi(X[:1])  # warm peak measurement
    _, mem_all = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    fid_all = (
        deletion_fidelity(system.clf, X, phi_all, bg_mean, k=k_del, seed=seed)["fidelity_gap"]
        if phi_all is not None and len(phi_all) > 0
        else float("nan")
    )
    out["always_on"] = {
        "shap_time_s": dt_all,
        "total_latency_ms_per_flow": float(np.mean(per_flow_always)) if per_flow_always else float("nan"),
        "pct_explained": 1.0,
        "peak_mem_mb": float(mem_all / 1e6),
        "fidelity_gap": fid_all,
        **_per_flow_latency_stats(per_flow_always),
    }

    # 2. Risk-triggered: per-flow timing for triggered subset
    risk_mask = d["R"] > tau_e
    per_flow_risk: list[float] = []
    phi_rows_risk = []
    for i in range(len(X)):
        if risk_mask[i]:
            t0 = time.perf_counter()
            phi_i, _ = shap_exp.phi_safe(X[i:i+1])
            shap_ms_i = (time.perf_counter() - t0) * 1000.0
            per_flow_risk.append(inf_ms_per_flow + shap_ms_i)
            if phi_i is not None:
                phi_rows_risk.append(phi_i[0])
        else:
            per_flow_risk.append(inf_ms_per_flow)
    phi_risk = np.stack(phi_rows_risk) if phi_rows_risk else None
    dt_risk = sum(t for t, triggered in zip(per_flow_risk, risk_mask) if triggered) / 1000.0
    fid_risk = (
        deletion_fidelity(system.clf, X[risk_mask], phi_risk, bg_mean, k=k_del, seed=seed)["fidelity_gap"]
        if phi_risk is not None and len(phi_risk) > 0
        else float("nan")
    )
    out["risk_triggered"] = {
        "shap_time_s": dt_risk,
        "total_latency_ms_per_flow": float(np.mean(per_flow_risk)) if per_flow_risk else float("nan"),
        "pct_explained": float(risk_mask.mean()),
        "peak_mem_mb": float(mem_all / 1e6),
        "fidelity_gap": fid_risk,
        **_per_flow_latency_stats(per_flow_risk),
    }

    # 3. Event-triggered: explain when not accepted (inspect events)
    evt_mask = ~d["accept"]
    per_flow_evt: list[float] = []
    phi_rows_evt = []
    for i in range(len(X)):
        if evt_mask[i]:
            t0 = time.perf_counter()
            phi_i, _ = shap_exp.phi_safe(X[i:i+1])
            shap_ms_i = (time.perf_counter() - t0) * 1000.0
            per_flow_evt.append(inf_ms_per_flow + shap_ms_i)
            if phi_i is not None:
                phi_rows_evt.append(phi_i[0])
        else:
            per_flow_evt.append(inf_ms_per_flow)
    phi_evt = np.stack(phi_rows_evt) if phi_rows_evt else None
    dt_evt = sum(t for t, triggered in zip(per_flow_evt, evt_mask) if triggered) / 1000.0
    fid_evt = (
        deletion_fidelity(system.clf, X[evt_mask], phi_evt, bg_mean, k=k_del, seed=seed)["fidelity_gap"]
        if phi_evt is not None and len(phi_evt) > 0
        else float("nan")
    )
    out["event_triggered"] = {
        "shap_time_s": dt_evt,
        "total_latency_ms_per_flow": float(np.mean(per_flow_evt)) if per_flow_evt else float("nan"),
        "pct_explained": float(evt_mask.mean()),
        "peak_mem_mb": float(mem_all / 1e6),
        "fidelity_gap": fid_evt,
        **_per_flow_latency_stats(per_flow_evt),
    }

    out["inspect_captured_by_risk_trigger"] = float((risk_mask & evt_mask).sum() / max(evt_mask.sum(), 1))
    out["speedup_vs_always_on"] = float(dt_all / max(dt_risk, 1e-9))
    return out

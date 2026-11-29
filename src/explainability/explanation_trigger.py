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


def compare_strategies(
    system,
    shap_exp,
    raw_df,
    X: np.ndarray,
    tau_e: float,
    k_del: int = 3,
    seed: int = 42,
) -> dict:
    """Benchmark always-on, risk-triggered, and event-triggered SHAP strategies."""
    t_inf0 = time.perf_counter()
    d = system.decide(raw_df)
    inf_time = time.perf_counter() - t_inf0

    n = max(len(X), 1)
    bg_mean = shap_exp.bg.mean(axis=0)
    def _latency_fields(dt: float) -> dict:
        ms_per_flow = 1000.0 * dt / n
        return {
            "latency_p50_ms": ms_per_flow,
            "latency_p95_ms": ms_per_flow,
            "latency_p99_ms": ms_per_flow,
        }
    out = {"inference_only_time_s": float(inf_time)}

    # 1. Always-on
    dt_all, mem_all, phi_all = _measure_shap_subset(shap_exp, X)
    fid_all = (
        deletion_fidelity(system.clf, X, phi_all, bg_mean, k=k_del, seed=seed)["fidelity_gap"]
        if phi_all is not None
        else float("nan")
    )
    out["always_on"] = {
        "shap_time_s": dt_all,
        "total_latency_ms_per_flow": 1000.0 * (inf_time + dt_all) / n,
        "pct_explained": 1.0,
        "peak_mem_mb": mem_all,
        "fidelity_gap": fid_all,
        **_latency_fields(dt_all),
    }

    # 2. Risk-triggered
    m = d["R"] > tau_e
    dt_risk, mem_risk, phi_risk = _measure_shap_subset(shap_exp, X[m])
    fid_risk = (
        deletion_fidelity(system.clf, X[m], phi_risk, bg_mean, k=k_del, seed=seed)["fidelity_gap"]
        if phi_risk is not None
        else float("nan")
    )
    out["risk_triggered"] = {
        "shap_time_s": dt_risk,
        "total_latency_ms_per_flow": 1000.0 * (inf_time + dt_risk) / n,
        "pct_explained": float(m.mean()),
        "peak_mem_mb": mem_risk,
        "fidelity_gap": fid_risk,
        **_latency_fields(dt_risk),
    }

    # 3. Event-triggered (~accept)
    e = ~d["accept"]
    dt_evt, mem_evt, phi_evt = _measure_shap_subset(shap_exp, X[e])
    fid_evt = (
        deletion_fidelity(system.clf, X[e], phi_evt, bg_mean, k=k_del, seed=seed)["fidelity_gap"]
        if phi_evt is not None
        else float("nan")
    )
    out["event_triggered"] = {
        "shap_time_s": dt_evt,
        "total_latency_ms_per_flow": 1000.0 * (inf_time + dt_evt) / n,
        "pct_explained": float(e.mean()),
        "peak_mem_mb": mem_evt,
        "fidelity_gap": fid_evt,
        **_latency_fields(dt_evt),
    }

    out["inspect_captured_by_risk_trigger"] = float((m & e).sum() / max(e.sum(), 1))
    out["speedup_vs_always_on"] = float(dt_all / max(dt_risk, 1e-9))
    return out

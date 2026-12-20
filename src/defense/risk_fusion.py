"""Risk fusion and source-validation calibration of (wu, wd, wv) and tau (Gap 2)."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from src.utils.leakage import DataSplit, require_source


def aurc(correct: np.ndarray, risk: np.ndarray, tie: np.ndarray | None = None) -> float:
    """Area under the risk-coverage curve; lower is better."""
    correct = np.asarray(correct, dtype=bool)
    risk = np.asarray(risk, dtype=float)
    if len(correct) != len(risk):
        raise ValueError("correct and risk must have the same length")
    if len(correct) == 0:
        raise ValueError("AURC requires at least one row")
    if not np.isfinite(risk).all():
        raise ValueError("risk must contain only finite values")
    rng = np.random.default_rng(0)
    tie = rng.random(len(risk)) if tie is None else np.asarray(tie, dtype=float)
    order = np.lexsort((tie, risk))
    error = (~correct).astype(float)
    cumulative_error = np.cumsum(error[order])
    coverage_error = cumulative_error / np.arange(1, len(error) + 1)
    return float(coverage_error.mean())


def risk_evaluation_metrics(
    correct: np.ndarray,
    risk: np.ndarray,
    tie: np.ndarray | None = None,
    capture_fraction: float = 0.20,
) -> dict:
    """AURC plus discrimination and highest-risk capture diagnostics."""
    correct = np.asarray(correct, dtype=bool)
    risk = np.asarray(risk, dtype=float)
    error = (~correct).astype(int)
    if len(np.unique(error)) < 2:
        raise ValueError("Both prediction outcomes are required for error AUROC/AP")
    rng = np.random.default_rng(0)
    tie = rng.random(len(risk)) if tie is None else np.asarray(tie, dtype=float)
    order = np.lexsort((tie, risk))
    k = max(1, int(round(capture_fraction * len(error))))
    captured = error[order[-k:]].sum() / max(error.sum(), 1)
    return {
        "aurc": aurc(correct, risk, tie),
        "error_auc": float(roc_auc_score(error, risk)),
        "error_ap": float(average_precision_score(error, risk)),
        "highest_risk_error_capture": float(captured),
        "risk_collapse": bool(np.ptp(risk) == 0),
    }


def selective_risk_at_coverage(
    R: np.ndarray,
    hard: np.ndarray,
    correct: np.ndarray,
    coverage: float,
) -> tuple[float, float, float]:
    """Accept lowest-risk `coverage` fraction (hard-invalid always abstained).

    Returns (selective_risk, tau, achieved_coverage).
    """
    R_eff = np.where(hard, np.inf, R)
    finite_mask = np.isfinite(R_eff)
    if not finite_mask.any():
        return 1.0, float("-inf"), 0.0
    tau = float(np.quantile(R_eff[finite_mask], coverage))
    acc = R_eff <= tau
    if not acc.any():
        return 1.0, tau, 0.0
    sel_risk = float((~correct[acc]).mean())
    return sel_risk, tau, float(acc.mean())


def simplex_grid(step: float = 0.1):
    """Yield (wu, wd, wv) tuples on the probability simplex with resolution `step`."""
    n = int(round(1.0 / step))
    for i in range(n + 1):
        for j in range(n + 1 - i):
            k = n - i - j
            yield (round(i * step, 6), round(j * step, 6), round(k * step, 6))


def calibrate_weights_and_tau(
    U: np.ndarray,
    D: np.ndarray,
    V: np.ndarray,
    hard: np.ndarray,
    correct: np.ndarray,
    s_val: DataSplit,
    target_coverage: float = 0.8,
    step: float = 0.1,
    active: tuple[int, int, int] = (1, 1, 1),
) -> dict:
    """Select risk weights and threshold tau minimising selective risk on SOURCE VALIDATION."""
    require_source(s_val, "risk_weight_calibration")
    if not any(active):
        raise ValueError("At least one risk signal must be active in `active`.")
    best = None
    for w in simplex_grid(step):
        if any((wi > 0) and (a == 0) for wi, a in zip(w, active)):
            continue
        if sum(w) <= 0:
            continue
        R = w[0] * U + w[1] * D + w[2] * V
        sr, tau, cov = selective_risk_at_coverage(R, hard, correct, target_coverage)
        if best is None or sr < best[0]:
            best = (sr, w, tau, cov)
    return {
        "weights": best[1],
        "tau": float(best[2]),
        "val_selective_risk": float(best[0]),
        "val_coverage": float(best[3]),
    }

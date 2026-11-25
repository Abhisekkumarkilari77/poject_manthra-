"""False-alarm-aware selective prediction evaluation & risk-coverage curves (Gap 3)."""

import numpy as np
from src.defense.risk_fusion import selective_risk_at_coverage


def evaluate_selective(
    y: np.ndarray,
    p: np.ndarray,
    R: np.ndarray,
    hard: np.ndarray,
    tau: float,
    threshold: float = 0.5,
) -> dict:
    """Compute coverage, selective risk, accepted FPR, overall FPR, and inspect count."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    yhat = (p >= threshold).astype(int)
    accept = (R <= tau) & (~hard)
    cov = float(accept.mean())

    fp_all = int(((yhat == 1) & (y == 0)).sum())
    tn_all = int(((yhat == 0) & (y == 0)).sum())
    fpr_all = float(fp_all / max(fp_all + tn_all, 1))

    if accept.any():
        ya, pa = y[accept], yhat[accept]
        sel_risk = float((pa != ya).mean())
        fp_acc = int(((pa == 1) & (ya == 0)).sum())
        tn_acc = int(((pa == 0) & (ya == 0)).sum())
        fpr_acc = float(fp_acc / max(fp_acc + tn_acc, 1))
        tp_acc = int(((pa == 1) & (ya == 1)).sum())
        fn_acc = int(((pa == 0) & (ya == 1)).sum())
        atk_rec_acc = float(tp_acc / max(tp_acc + fn_acc, 1))
    else:
        sel_risk = float("nan")
        fpr_acc = float("nan")
        atk_rec_acc = float("nan")

    return {
        "coverage": cov,
        "selective_risk": sel_risk,
        "fpr_accepted": fpr_acc,
        "fpr_all": fpr_all,
        "attack_recall_accepted": atk_rec_acc,
        "n_accepted": int(accept.sum()),
        "n_inspect": int((~accept).sum()),
    }


def risk_coverage_curve(
    y: np.ndarray,
    p: np.ndarray,
    R: np.ndarray,
    hard: np.ndarray,
    threshold: float = 0.5,
):
    """Return sorted (coverage, selective_risk) arrays excluding hard-invalid flows."""
    y = np.asarray(y, dtype=int)
    yhat = (np.asarray(p, dtype=float) >= threshold).astype(int)
    wrong = (yhat != y).astype(float)
    order = np.argsort(np.where(hard, np.inf, R), kind="mergesort")
    csum = np.cumsum(wrong[order])
    k = np.arange(1, len(y) + 1)
    cov = k / len(y)
    risk = csum / k
    keep = ~hard[order]
    return cov[keep], risk[keep]


def compare_selective_methods(
    y: np.ndarray,
    p: np.ndarray,
    U: np.ndarray,
    R: np.ndarray,
    hard: np.ndarray,
    coverages: list[float] = (0.5, 0.7, 0.8, 0.9),
    threshold: float = 0.5,
) -> list[dict]:
    """Compare RF (no abstention), U-only abstention, and QACS 3-signal abstention."""
    y = np.asarray(y, dtype=int)
    yhat = (np.asarray(p, dtype=float) >= threshold).astype(int)
    correct = yhat == y
    no_hard = np.zeros_like(hard, dtype=bool)
    rows = []

    # Baseline RF at full coverage (1.0)
    base = evaluate_selective(
        y,
        p,
        np.zeros(len(y)),
        no_hard,
        tau=1.0,
        threshold=threshold,
    )
    rows.append({"method": "rf_no_abstention", "target_coverage": 1.0, **base})

    for cov in coverages:
        _, tau_u, _ = selective_risk_at_coverage(U, no_hard, correct, cov)
        res_u = evaluate_selective(y, p, U, no_hard, tau_u, threshold=threshold)
        rows.append({"method": "uncertainty_only", "target_coverage": cov, **res_u})

        _, tau_r, _ = selective_risk_at_coverage(R, hard, correct, cov)
        res_r = evaluate_selective(y, p, R, hard, tau_r, threshold=threshold)
        rows.append({"method": "qacs_three_signal", "target_coverage": cov, **res_r})
    return rows

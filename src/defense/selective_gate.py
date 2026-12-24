"""False-alarm-aware selective prediction evaluation & risk-coverage curves (Gap 3)."""

import numpy as np
from src.defense.risk_fusion import selective_risk_at_coverage


def evaluate_selective_policy(
    y: np.ndarray,
    p: np.ndarray,
    risk: np.ndarray,
    hard: np.ndarray,
    source_threshold: float,
    minimum_coverage: float,
    maximum_fpr: float,
    threshold: float = 0.5,
) -> dict:
    """Evaluate one frozen source threshold against target outcomes."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    risk = np.asarray(risk, dtype=float)
    hard = np.asarray(hard, dtype=bool)
    if not (0.0 <= minimum_coverage <= 1.0):
        raise ValueError("minimum_coverage must be in [0, 1]")
    if not (0.0 <= maximum_fpr <= 1.0):
        raise ValueError("maximum_fpr must be in [0, 1]")
    if not (0.0 <= source_threshold <= 1.0):
        raise ValueError("source_threshold must be in [0, 1]")

    accept = (risk <= source_threshold) & (~hard)
    result = evaluate_selective(
        y, p, risk, hard, source_threshold, threshold=threshold
    )
    coverage = float(accept.mean())
    accepted_fpr = result["fpr_accepted"]
    result.update(
        source_threshold=float(source_threshold),
        minimum_coverage=float(minimum_coverage),
        maximum_fpr=float(maximum_fpr),
        coverage=float(coverage),
        feasible=bool(
            coverage >= minimum_coverage
            and np.isfinite(accepted_fpr)
            and accepted_fpr <= maximum_fpr
        ),
    )
    return result


def evaluate_selective(
    y: np.ndarray,
    p: np.ndarray,
    R: np.ndarray,
    hard: np.ndarray,
    tau: float,
    threshold: float = 0.5,
    *,
    masks: dict | None = None,
    mask_id: str = "main",
) -> dict:
    """Compute coverage, selective risk, accepted FPR, overall FPR, and inspect count."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    yhat = (p >= threshold).astype(int)
    accept = (R <= tau) & (~hard)
    if masks is not None:
        if mask_id in masks:
            raise ValueError(f"Duplicate acceptance mask: {mask_id}")
        masks[mask_id] = accept.copy()
    cov = float(accept.mean())
    attacks = int((y == 1).sum())
    accepted_tp = int((accept & (yhat == 1) & (y == 1)).sum())

    fp_all = int(((yhat == 1) & (y == 0)).sum())
    tn_all = int(((yhat == 0) & (y == 0)).sum())
    fpr_all = float(fp_all / max(fp_all + tn_all, 1))

    if accept.any():
        ya, pa = y[accept], yhat[accept]
        sel_risk = float((pa != ya).mean())
        fp_acc = int(((pa == 1) & (ya == 0)).sum())
        tn_acc = int(((pa == 0) & (ya == 0)).sum())
        fpr_acc = float(fp_acc / (fp_acc + tn_acc)) if fp_acc + tn_acc else float("nan")
        tp_acc = int(((pa == 1) & (ya == 1)).sum())
        fn_acc = int(((pa == 0) & (ya == 1)).sum())
        atk_rec_acc = float(tp_acc / (tp_acc + fn_acc)) if tp_acc + fn_acc else float("nan")
    else:
        sel_risk = float("nan")
        fpr_acc = float("nan")
        atk_rec_acc = float("nan")

    return {
        **({"mask_id": mask_id} if masks is not None else {}),
        "risk_status": "defined" if accept.any() else "undefined_zero_accepted",
        "coverage": cov,
        "auto_recall": accepted_tp / attacks if attacks else float("nan"),
        "accepted_tp": accepted_tp,
        "total_attacks": attacks,
        "inspection_rate": float((~accept).mean()),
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
    source_U: np.ndarray | None = None,
    source_R: np.ndarray | None = None,
    source_hard: np.ndarray | None = None,
    masks: dict | None = None,
) -> list[dict]:
    """Compare selective methods using source-fitted coverage cutoffs when provided."""
    y = np.asarray(y, dtype=int)
    no_hard = np.zeros_like(hard, dtype=bool)
    rows = []

    # Baseline RF at full coverage (1.0)
    base = evaluate_selective(
        y,
        p,
        np.zeros(len(y)),
        no_hard,
        tau=1.0, masks=masks, mask_id="rf_no_abstention",
        threshold=threshold,
    )
    rows.append({
        "method": "rf_no_abstention",
        "mode": "automatic",
        "target_coverage": 1.0,
        **base,
    })

    if source_U is None or source_R is None or source_hard is None:
        raise ValueError("Source U, R, and hard-invalid arrays are required for calibration.")
    U_reference = np.asarray(source_U, dtype=float)
    R_reference = np.asarray(source_R, dtype=float)
    hard_reference = np.asarray(source_hard, dtype=bool)
    if not (
        len(U_reference) == len(R_reference) == len(hard_reference)
    ):
        raise ValueError("Source risk arrays and hard-invalid flags must align.")

    for cov in coverages:
        source_correct = np.ones(len(U_reference), dtype=bool)
        _, tau_u, source_cov_u = selective_risk_at_coverage(
            U_reference, hard_reference, source_correct, cov
        )
        res_u = evaluate_selective(y, p, U, hard, tau_u, threshold=threshold,
                                   masks=masks, mask_id=f"uncertainty_only_{cov}")
        rows.append(
            {
                "method": "uncertainty_only",
                "mode": "source_calibrated",
                "target_coverage": cov,
                "source_calibrated_coverage": source_cov_u,
                "source_threshold": tau_u,
                **res_u,
            }
        )

        _, tau_r, source_cov_r = selective_risk_at_coverage(
            R_reference, hard_reference, source_correct, cov
        )
        res_r = evaluate_selective(y, p, R, hard, tau_r, threshold=threshold,
                                   masks=masks, mask_id=f"qacs_three_signal_{cov}")
        rows.append(
            {
                "method": "qacs_three_signal",
                "mode": "source_calibrated",
                "target_coverage": cov,
                "source_calibrated_coverage": source_cov_r,
                "source_threshold": tau_r,
                **res_r,
            }
        )
    return rows

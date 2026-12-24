"""Exact discrete Pareto prefix optimizer for class-conditional thresholds (Gap 3)."""

from __future__ import annotations

import numpy as np


def _prefix_stats(
    risk: np.ndarray,
    y_true: np.ndarray,
    eligible: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return unique ascending thresholds + cumulative (total, TP, FP, TN, FN) at tie boundaries."""
    elig_idx = np.flatnonzero(eligible)
    if len(elig_idx) == 0:
        return np.array([-np.inf]), np.array([0]), np.array([0]), np.array([0])
    r = risk[elig_idx]
    yt = y_true[elig_idx]
    order = np.argsort(r, kind="mergesort")
    r_s = r[order]
    yt_s = yt[order]

    # Group equal risk scores so ties are handled deterministically together
    uniq_vals, counts = np.unique(r_s, return_counts=True)
    ends = np.cumsum(counts) - 1
    cum_pos = np.cumsum(yt_s == 1)[ends]
    cum_neg = np.cumsum(yt_s == 0)[ends]

    thrs = np.concatenate([np.array([-np.inf]), uniq_vals])
    n_acc = np.concatenate([np.array([0]), ends + 1])
    n_pos = np.concatenate([np.array([0]), cum_pos])
    n_neg = np.concatenate([np.array([0]), cum_neg])
    return thrs, n_acc, n_pos, n_neg


def exact_pareto_search(
    risk: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    eligible: np.ndarray,
    min_coverage: float,
    max_fpr: float,
    require_zero_recall_loss: bool = True,
) -> dict[str, object]:
    """Exact prefix search over (tau_0, tau_1) minimizing accepted FPR under constraints."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    elig = np.asarray(eligible, dtype=bool)
    n_total = len(yt)
    tp_base = int(((yt == 1) & (yp == 1)).sum())
    min_acc = int(np.ceil(min_coverage * n_total))

    # Predicted Benign (0): accepted rows contribute TN (yt==0) and FN (yt==1)
    t0, acc0, fn0, tn0 = _prefix_stats(risk, yt, elig & (yp == 0))
    # Predicted Attack (1): accepted rows contribute TP (yt==1) and FP (yt==0)
    t1, acc1, tp1, fp1 = _prefix_stats(risk, yt, elig & (yp == 1))

    best_feasible: dict[str, object] | None = None
    best_recall_zero: dict[str, object] | None = None

    for j in range(len(t1)):
        tp = int(tp1[j])
        if require_zero_recall_loss and tp < tp_base:
            continue
        fp = int(fp1[j])
        a1 = int(acc1[j])

        # Vectorized evaluation across all prefixes i of predicted Benign
        n_acc = a1 + acc0
        ben_acc = fp + tn0
        valid_cov = n_acc >= min_acc
        valid_den = ben_acc > 0
        mask = valid_cov & valid_den
        if not np.any(mask):
            continue

        fpr_arr = np.where(mask, fp / np.maximum(1, ben_acc), np.inf)
        i_best = int(np.argmin(fpr_arr))
        cand_fpr = float(fpr_arr[i_best])
        cand_cov = float(n_acc[i_best] / max(1, n_total))

        cand = {
            "tau_0": float(t0[i_best]),
            "tau_1": float(t1[j]),
            "accepted_fpr": cand_fpr,
            "coverage": cand_cov,
            "tp_acc": tp,
            "tp_base": tp_base,
        }
        if best_recall_zero is None or (cand_fpr < float(best_recall_zero["accepted_fpr"])):
            best_recall_zero = cand
        if cand_fpr <= max_fpr:
            if best_feasible is None or (cand_fpr < float(best_feasible["accepted_fpr"])) or (
                cand_fpr == float(best_feasible["accepted_fpr"]) and cand_cov > float(best_feasible["coverage"])
            ):
                best_feasible = cand

    if best_feasible is not None:
        return {"feasible": True, "reason": "ok", **best_feasible}
    if best_recall_zero is not None:
        return {"feasible": False, "reason": "fpr_cap_exceeded_at_zero_recall_loss", **best_recall_zero}
    return {
        "feasible": False,
        "reason": "zero_recall_loss_and_coverage_infeasible",
        "tau_0": float(t0[-1]),
        "tau_1": float(t1[-1]),
        "accepted_fpr": float("nan"),
        "coverage": float((acc0[-1] + acc1[-1]) / max(1, n_total)),
        "tp_acc": int(tp1[-1]),
        "tp_base": tp_base,
    }

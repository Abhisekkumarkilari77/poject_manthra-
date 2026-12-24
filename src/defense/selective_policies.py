"""Constrained & class-conditional selective prediction policies (Gap 3 Phase 7)."""

from __future__ import annotations

import numpy as np


def class_conditional_accept(
    risk: np.ndarray,
    y_pred: np.ndarray,
    tau_normal: float,
    tau_attack: float,
) -> np.ndarray:
    """Return boolean mask of accepted predictions using class-specific thresholds."""
    r = np.asarray(risk, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=int)
    return np.where(yp == 0, r <= tau_normal, r <= tau_attack)


def evaluate_selective_mask(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    accepted: np.ndarray,
) -> dict[str, float]:
    """Compute operational selective metrics without target-label leakage."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    acc = np.asarray(accepted, dtype=bool)
    n = float(len(yt))
    if n == 0:
        return {
            "coverage": 0.0,
            "inspection_rate": 1.0,
            "auto_recall": 0.0,
            "accepted_recall": 0.0,
            "accepted_fpr": 0.0,
        }
    total_pos = int((yt == 1).sum())
    tp_acc = int(((yt == 1) & (yp == 1) & acc).sum())
    fn_acc = int(((yt == 1) & (yp == 0) & acc).sum())
    fp_acc = int(((yt == 0) & (yp == 1) & acc).sum())
    tn_acc = int(((yt == 0) & (yp == 0) & acc).sum())
    cov = float(acc.mean())
    auto_rec = tp_acc / total_pos if total_pos > 0 else 0.0
    acc_pos = tp_acc + fn_acc
    acc_rec = tp_acc / acc_pos if acc_pos > 0 else 0.0
    acc_neg = fp_acc + tn_acc
    acc_fpr = fp_acc / acc_neg if acc_neg > 0 else 0.0
    return {
        "coverage": cov,
        "inspection_rate": 1.0 - cov,
        "auto_recall": auto_rec,
        "accepted_recall": acc_rec,
        "accepted_fpr": acc_fpr,
    }

"""Differentiable Joint Training Loss for Gap 2 + Gap 3."""

from __future__ import annotations

import numpy as np

from src.defense.joint_risk.pairwise_ranking import pairwise_ranking_loss


def compute_joint_training_loss(
    risk_scores: np.ndarray,
    errors: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    tau_accept: float = 0.5,
    fpr_cap: float = 0.10,
    target_coverage: float = 0.80,
    weights: tuple[float, ...] = (1.0, 1.0, 0.5, 0.5, 0.5, 0.25),
) -> dict[str, float]:
    """Compute decomposed differentiable joint loss components."""
    r = np.clip(np.asarray(risk_scores, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    err = np.asarray(errors, dtype=np.float64)
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    g = np.asarray(groups)

    l_err = float(np.mean(-(err * np.log(r) + (1.0 - err) * np.log(1.0 - r))))
    l_rank = pairwise_ranking_loss(r, err.astype(int))

    # Worst-group BCE
    group_losses = []
    for gv in np.unique(g):
        m = g == gv
        if m.any():
            group_losses.append(float(np.mean(-(err[m] * np.log(r[m]) + (1.0 - err[m]) * np.log(1.0 - r[m])))))
    l_dro = max(group_losses) if group_losses else l_err

    # Soft acceptance probability around tau_accept
    soft_acc = 1.0 / (1.0 + np.exp(np.clip((r - tau_accept) * 10.0, -30.0, 30.0)))
    cov = float(np.mean(soft_acc))
    l_cov = max(0.0, target_coverage - cov) ** 2

    neg_pred_pos = (yt == 0) & (yp == 1)
    soft_fp = float(np.sum(soft_acc[neg_pred_pos]))
    soft_tn = float(np.sum(soft_acc[(yt == 0) & (yp == 0)]))
    soft_fpr = soft_fp / max(1e-6, soft_fp + soft_tn)
    l_fpr = max(0.0, soft_fpr - fpr_cap) ** 2

    pos_pred_pos = (yt == 1) & (yp == 1)
    base_tp = float(pos_pred_pos.sum())
    soft_tp = float(np.sum(soft_acc[pos_pred_pos]))
    l_rec = max(0.0, (base_tp - soft_tp) / max(1.0, float((yt == 1).sum()))) ** 2

    w1, w2, w3, w4, w5, w6 = weights
    total = w1 * l_err + w2 * l_rank + w3 * l_dro + w4 * l_fpr + w5 * l_rec + w6 * l_cov
    return {
        "total": float(total),
        "l_err": l_err,
        "l_rank": l_rank,
        "l_dro": l_dro,
        "l_fpr": l_fpr,
        "l_rec": l_rec,
        "l_cov": l_cov,
    }

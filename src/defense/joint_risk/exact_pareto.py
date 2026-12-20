"""J6: Exact Safety-Constrained Discrete Pareto Prefix Optimization."""

from __future__ import annotations

import numpy as np

from src.defense.pareto_optimizer import exact_pareto_search


def optimize_exact_pareto(
    risk_conditional: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    eligible_mask: np.ndarray | None = None,
    min_coverage: float = 0.80,
    max_fpr: float = 0.10,
    require_zero_recall_loss: bool = True,
) -> dict:
    """Wrapper over exact_pareto_search using conditional risk (R_FN for y_hat=0, R_FP for y_hat=1)."""
    elig = np.ones(len(y_true), dtype=bool) if eligible_mask is None else np.asarray(eligible_mask, dtype=bool)
    return exact_pareto_search(
        risk=np.asarray(risk_conditional, dtype=np.float64),
        y_true=np.asarray(y_true, dtype=int),
        y_pred=np.asarray(y_pred, dtype=int),
        eligible=elig,
        min_coverage=float(min_coverage),
        max_fpr=float(max_fpr),
        require_zero_recall_loss=bool(require_zero_recall_loss),
    )

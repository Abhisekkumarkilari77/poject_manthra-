"""Frozen Conformal + Pareto selective prediction policy (Gap 3)."""

from __future__ import annotations

import numpy as np


def apply_conformal_pareto_policy(
    risk: np.ndarray,
    y_pred: np.ndarray,
    tau_0: float,
    tau_1: float,
    conformal_eligible: np.ndarray | None = None,
) -> np.ndarray:
    """Return acceptance boolean mask (True = Accept Benign/Attack, False = Inspect)."""
    r = np.asarray(risk, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=int)
    acc = np.where(yp == 0, r <= tau_0, r <= tau_1)
    if conformal_eligible is not None:
        acc = acc & np.asarray(conformal_eligible, dtype=bool)
    return acc

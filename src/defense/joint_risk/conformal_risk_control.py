"""J5: Class-Conditional Conformal Risk Control (C01..C06)."""

from __future__ import annotations

import numpy as np


class ConformalRiskController:
    """Computes source-calibrated class-conditional risk budgets tau_0 (FN) and tau_1 (FP)."""

    def __init__(self, alpha_0: float = 0.10, alpha_1: float = 0.10) -> None:
        self.alpha_0 = float(alpha_0)
        self.alpha_1 = float(alpha_1)

    @staticmethod
    def _finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
        n = len(scores)
        if n == 0:
            return float("inf")
        k = int(np.ceil((n + 1) * (1.0 - alpha)))
        if k > n:
            return float("inf")
        s_sorted = np.sort(np.asarray(scores, dtype=np.float64))
        return float(s_sorted[max(0, k - 1)])

    def fit(
        self,
        r_fn_cal: np.ndarray,
        r_fp_cal: np.ndarray,
        y_pred_cal: np.ndarray,
        y_true_cal: np.ndarray,
    ) -> "ConformalRiskController":
        yp = np.asarray(y_pred_cal, dtype=int)
        yt = np.asarray(y_true_cal, dtype=int)
        # Correct predictions define the reference risk distribution for benign/attack acceptance
        ben_ok = r_fn_cal[(yp == 0) & (yt == 0)]
        att_ok = r_fp_cal[(yp == 1) & (yt == 1)]
        self.tau_0_ = self._finite_sample_quantile(ben_ok, self.alpha_0)
        self.tau_1_ = self._finite_sample_quantile(att_ok, self.alpha_1)
        self.n_ben_ok_ = int(len(ben_ok))
        self.n_att_ok_ = int(len(att_ok))
        return self

    def eligibility_mask(
        self,
        r_fn: np.ndarray,
        r_fp: np.ndarray,
        y_pred: np.ndarray,
    ) -> np.ndarray:
        yp = np.asarray(y_pred, dtype=int)
        a0 = np.asarray(r_fn, dtype=np.float64) <= self.tau_0_
        a1 = np.asarray(r_fp, dtype=np.float64) <= self.tau_1_
        return np.where(yp == 0, a0, a1)

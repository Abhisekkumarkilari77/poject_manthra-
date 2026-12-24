"""Source-benign PCA reconstruction residual signal V_pca (Gap 2)."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler


class BenignPCAConsistency:
    """Fit PCA strictly on source benign flows and score normalized reconstruction error."""

    def __init__(self, max_components: int | None = None, eps: float = 1e-8) -> None:
        self.max_components = max_components
        self.eps = eps
        self.active_cols_: np.ndarray | None = None
        self.scaler_: RobustScaler | None = None
        self.pca_: PCA | None = None
        self.cal_q_: np.ndarray | None = None

    def fit(self, X_benign: np.ndarray, X_cal_benign: np.ndarray | None = None) -> "BenignPCAConsistency":
        arr = np.nan_to_num(np.asarray(X_benign, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        stds = np.std(arr, axis=0)
        active = np.flatnonzero(stds > self.eps)
        if len(active) < 2:
            active = np.arange(arr.shape[1])
        self.active_cols_ = active
        sub = arr[:, active]

        self.scaler_ = RobustScaler()
        Xs = self.scaler_.fit_transform(sub)

        d = Xs.shape[1]
        n = Xs.shape[0]
        max_r = min(d - 1, n - 1)
        if max_r < 1:
            max_r = 1
        rank = max_r if self.max_components is None else max(1, min(self.max_components, max_r))
        self.pca_ = PCA(n_components=rank, random_state=42)
        self.pca_.fit(Xs)

        cal_src = arr if X_cal_benign is None else np.nan_to_num(np.asarray(X_cal_benign, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        self.cal_q_ = np.sort(self.raw_residual(cal_src))
        return self

    def raw_residual(self, X: np.ndarray) -> np.ndarray:
        if self.active_cols_ is None or self.scaler_ is None or self.pca_ is None:
            raise RuntimeError("BenignPCAConsistency must be fitted before scoring.")
        arr = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        Xs = self.scaler_.transform(arr[:, self.active_cols_])
        recon = self.pca_.inverse_transform(self.pca_.transform(Xs))
        return np.sum((Xs - recon) ** 2, axis=1)

    def score(self, X: np.ndarray) -> np.ndarray:
        if self.cal_q_ is None or len(self.cal_q_) == 0:
            raise RuntimeError("BenignPCAConsistency calibration residuals missing.")
        q = self.raw_residual(X)
        idx = np.searchsorted(self.cal_q_, q, side="right")
        return np.clip(idx / float(len(self.cal_q_)), 0.0, 1.0)

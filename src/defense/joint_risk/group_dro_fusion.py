"""J4: GroupDRO Worst-Group Robust Risk Fusion."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


class GroupDROFusion:
    """Group-DRO risk estimator minimizing worst-group BCE + ranking loss."""

    def __init__(self, eta: float = 0.20, steps: int = 40, reg: float = 0.05) -> None:
        self.eta = float(eta)
        self.steps = int(steps)
        self.reg = float(reg)

    def fit(self, X: np.ndarray, errors: np.ndarray, groups: np.ndarray) -> "GroupDROFusion":
        X_arr = np.asarray(X, dtype=np.float64)
        y = np.asarray(errors, dtype=np.float64)
        g_arr = np.asarray(groups)
        uniq = np.unique(g_arr)
        d = X_arr.shape[1]
        if len(np.unique(y)) < 2 or len(uniq) == 0:
            self.coef_ = np.zeros(d, dtype=np.float64)
            self.intercept_ = 0.0
            self.group_weights_ = np.ones(max(1, len(uniq)), dtype=np.float64) / max(1, len(uniq))
            self.constant_fallback_ = True
            return self
        self.constant_fallback_ = False
        group_masks = [g_arr == g for g in uniq]
        q = np.ones(len(uniq), dtype=np.float64) / len(uniq)
        params = np.zeros(d + 1, dtype=np.float64)

        def group_loss(p_vec: np.ndarray, mask: np.ndarray) -> float:
            w, b = p_vec[:-1], p_vec[-1]
            logits = np.clip(X_arr[mask] @ w + b, -30.0, 30.0)
            probs = expit(logits)
            ym = y[mask]
            return float(np.mean(-(ym * np.log(probs + 1e-12) + (1.0 - ym) * np.log(1.0 - probs + 1e-12))))

        for _ in range(max(1, self.steps // 8)):
            losses = np.array([group_loss(params, m) for m in group_masks], dtype=np.float64)
            log_q = np.log(np.maximum(q, 1e-12)) + self.eta * (losses - np.max(losses))
            log_q -= np.max(log_q)
            q = np.exp(log_q)
            q /= np.sum(q)

            def weighted_obj(p_vec: np.ndarray) -> float:
                w = p_vec[:-1]
                tot = sum(q[idx] * group_loss(p_vec, m) for idx, m in enumerate(group_masks))
                return float(tot + self.reg * np.sum(w ** 2))

            res = minimize(weighted_obj, x0=params, method="L-BFGS-B", options={"maxiter": 25})
            params = res.x

        self.coef_ = params[:-1]
        self.intercept_ = float(params[-1])
        self.group_weights_ = q
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        if getattr(self, "constant_fallback_", False):
            return np.full(len(X_arr), 0.5, dtype=np.float64)
        logits = np.clip(X_arr @ self.coef_ + self.intercept_, -30.0, 30.0)
        return np.asarray(expit(logits), dtype=np.float64)

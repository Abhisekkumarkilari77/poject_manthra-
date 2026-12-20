"""Guarded logit-offset residual risk fusion (Gap 2)."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(p, eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-zc))


class GuardedResidualFusion:
    """R(x) = sigmoid(logit(b(D)) + g(D) * h(U, V)) with source-only fallback."""

    def __init__(self, residual_cap: float = 1.5, reg_c: float = 0.5) -> None:
        self.residual_cap = residual_cap
        self.reg_c = reg_c
        self.base_d_: IsotonicRegression | None = None
        self.res_model_: LogisticRegression | None = None
        self.gate_c_: float = 0.5
        self.gate_t_: float = 0.15
        self.fallback_to_d_: bool = False

    def fit(
        self,
        D: np.ndarray,
        U: np.ndarray,
        V: np.ndarray,
        errors: np.ndarray,
        compute_aurc_fn,
    ) -> "GuardedResidualFusion":
        d = np.asarray(D, dtype=np.float64)
        u = np.asarray(U, dtype=np.float64)
        v = np.asarray(V, dtype=np.float64)
        e = np.asarray(errors, dtype=int)

        self.base_d_ = IsotonicRegression(out_of_bounds="clip")
        b_d = np.clip(self.base_d_.fit_transform(d, e), 1e-4, 1.0 - 1e-4)

        self.gate_c_ = float(np.quantile(d, 0.80))
        self.gate_t_ = max(0.05, float(np.std(d) * 0.5))

        if len(np.unique(e)) < 2:
            self.fallback_to_d_ = True
            return self

        X_uv = np.column_stack([u, v])
        self.res_model_ = LogisticRegression(C=self.reg_c, max_iter=300, random_state=42)
        self.res_model_.fit(X_uv, e)

        # Check source non-degradation vs D-only; fallback to D-only if worse on source
        r_src = self.predict_risk(d, u, v)
        if compute_aurc_fn(e, r_src) > compute_aurc_fn(e, d):
            self.fallback_to_d_ = True
        else:
            self.fallback_to_d_ = False
        return self

    def predict_risk(self, D: np.ndarray, U: np.ndarray, V: np.ndarray) -> np.ndarray:
        d = np.asarray(D, dtype=np.float64)
        if self.fallback_to_d_ or self.base_d_ is None or self.res_model_ is None:
            return d
        u = np.asarray(U, dtype=np.float64)
        v = np.asarray(V, dtype=np.float64)
        b_d = np.clip(self.base_d_.predict(d), 1e-4, 1.0 - 1e-4)
        g_d = _sigmoid((self.gate_c_ - d) / self.gate_t_)
        h_uv = np.clip(
            self.res_model_.decision_function(np.column_stack([u, v])),
            -self.residual_cap,
            self.residual_cap,
        )
        return _sigmoid(_logit(b_d) + g_d * h_uv)

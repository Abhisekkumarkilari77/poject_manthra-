"""J3: Differentiable Pairwise Risk-Ranking Loss and Optimizer."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def pairwise_ranking_loss(
    scores: np.ndarray,
    errors: np.ndarray,
    max_pairs: int = 2000,
    seed: int = 42,
) -> float:
    """Logistic pairwise ranking loss: mean log(1 + exp(r_j - r_i)) for err_i=1, err_j=0."""
    r = np.asarray(scores, dtype=np.float64)
    e = np.asarray(errors, dtype=int)
    pos_idx = np.where(e == 1)[0]
    neg_idx = np.where(e == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return 0.0
    rng = np.random.default_rng(seed)
    n_pairs = min(max_pairs, len(pos_idx) * len(neg_idx))
    pi = rng.choice(pos_idx, size=n_pairs, replace=True)
    nj = rng.choice(neg_idx, size=n_pairs, replace=True)
    diff = np.clip(r[nj] - r[pi], -30.0, 30.0)
    return float(np.mean(np.log1p(np.exp(diff))))


class PairwiseRankRiskModel:
    """Linear/MLP-feature risk scorer trained with BCE + Pairwise Ranking + Calibration + L2."""

    def __init__(
        self,
        lambda_bce: float = 1.0,
        lambda_rank: float = 1.0,
        lambda_cal: float = 0.25,
        lambda_reg: float = 0.05,
        max_pairs: int = 2000,
        random_state: int = 42,
    ) -> None:
        self.lambda_bce = float(lambda_bce)
        self.lambda_rank = float(lambda_rank)
        self.lambda_cal = float(lambda_cal)
        self.lambda_reg = float(lambda_reg)
        self.max_pairs = int(max_pairs)
        self.random_state = int(random_state)

    def fit(self, X: np.ndarray, errors: np.ndarray, sample_weight: np.ndarray | None = None) -> "PairwiseRankRiskModel":
        X_arr = np.asarray(X, dtype=np.float64)
        y = np.asarray(errors, dtype=np.float64)
        n, d = X_arr.shape
        if len(np.unique(y)) < 2:
            self.coef_ = np.zeros(d, dtype=np.float64)
            self.intercept_ = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
            self.constant_fallback_ = True
            return self
        self.constant_fallback_ = False
        w_sample = np.ones(n, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        w_sample = w_sample / max(1e-12, float(np.mean(w_sample)))

        rng = np.random.default_rng(self.random_state)
        pos_idx = np.where(y == 1)[0]
        neg_idx = np.where(y == 0)[0]
        n_pairs = min(self.max_pairs, len(pos_idx) * len(neg_idx))
        pi = rng.choice(pos_idx, size=n_pairs, replace=True)
        nj = rng.choice(neg_idx, size=n_pairs, replace=True)

        def obj(params: np.ndarray) -> float:
            w, b = params[:-1], params[-1]
            logits = np.clip(X_arr @ w + b, -30.0, 30.0)
            p = expit(logits)
            bce = float(np.mean(w_sample * (-(y * np.log(p + 1e-12) + (1.0 - y) * np.log(1.0 - p + 1e-12)))))
            diff = np.clip(p[nj] - p[pi], -30.0, 30.0)
            rank = float(np.mean(np.log1p(np.exp(diff))))
            cal = float((np.mean(p) - np.mean(y)) ** 2)
            reg = float(np.sum(w ** 2))
            return self.lambda_bce * bce + self.lambda_rank * rank + self.lambda_cal * cal + self.lambda_reg * reg

        res = minimize(obj, x0=np.zeros(d + 1, dtype=np.float64), method="L-BFGS-B", options={"maxiter": 120})
        self.coef_ = res.x[:-1]
        self.intercept_ = float(res.x[-1])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        if getattr(self, "constant_fallback_", False):
            return np.full(len(X_arr), self.intercept_, dtype=np.float64)
        logits = np.clip(X_arr @ self.coef_ + self.intercept_, -30.0, 30.0)
        return np.asarray(expit(logits), dtype=np.float64)

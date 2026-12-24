"""J2: Class-Conditional Error Risk Estimator (ERR, FP, and FN Heads)."""

from __future__ import annotations

import numpy as np

from src.defense.joint_risk.group_dro_fusion import GroupDROFusion
from src.defense.joint_risk.pairwise_ranking import PairwiseRankRiskModel


class ConditionalRiskEstimator:
    """Fits Head C (general error), Head A (FP given y_hat=1), and Head B (FN given y_hat=0)."""

    def __init__(
        self,
        use_ranking: bool = True,
        use_group_dro: bool = False,
        lambda_bce: float = 1.0,
        lambda_rank: float = 1.0,
        lambda_cal: float = 0.25,
        lambda_reg: float = 0.05,
        eta: float = 0.20,
        random_state: int = 42,
    ) -> None:
        self.use_ranking = bool(use_ranking)
        self.use_group_dro = bool(use_group_dro)
        self.lambda_bce = float(lambda_bce)
        self.lambda_rank = float(lambda_rank)
        self.lambda_cal = float(lambda_cal)
        self.lambda_reg = float(lambda_reg)
        self.eta = float(eta)
        self.random_state = int(random_state)

    def _make_head(self):
        if self.use_group_dro:
            return GroupDROFusion(eta=self.eta, reg=self.lambda_reg)
        return PairwiseRankRiskModel(
            lambda_bce=self.lambda_bce,
            lambda_rank=self.lambda_rank if self.use_ranking else 0.0,
            lambda_cal=self.lambda_cal,
            lambda_reg=self.lambda_reg,
            random_state=self.random_state,
        )

    def _fit_head(self, head, X: np.ndarray, y_err: np.ndarray, groups: np.ndarray | None):
        if self.use_group_dro:
            g = np.zeros(len(y_err), dtype=int) if groups is None else groups
            return head.fit(X, y_err, g)
        return head.fit(X, y_err)

    def fit(
        self,
        source_oof_features: np.ndarray,
        source_oof_predictions: np.ndarray,
        source_labels: np.ndarray,
        source_groups: np.ndarray | None = None,
    ) -> "ConditionalRiskEstimator":
        X = np.asarray(source_oof_features, dtype=np.float64)
        yp = np.asarray(source_oof_predictions, dtype=int)
        yt = np.asarray(source_labels, dtype=int)

        err_all = (yp != yt).astype(int)
        mask_pos = yp == 1
        mask_neg = yp == 0
        err_fp = (yt[mask_pos] == 0).astype(int) if mask_pos.any() else np.array([], dtype=int)
        err_fn = (yt[mask_neg] == 1).astype(int) if mask_neg.any() else np.array([], dtype=int)

        self.head_err_ = self._fit_head(self._make_head(), X, err_all, source_groups)

        if mask_pos.sum() >= 10 and len(np.unique(err_fp)) >= 2:
            g_pos = None if source_groups is None else np.asarray(source_groups)[mask_pos]
            self.head_fp_ = self._fit_head(self._make_head(), X[mask_pos], err_fp, g_pos)
            self.fp_fallback_ = False
        else:
            self.head_fp_ = self.head_err_
            self.fp_fallback_ = True

        if mask_neg.sum() >= 10 and len(np.unique(err_fn)) >= 2:
            g_neg = None if source_groups is None else np.asarray(source_groups)[mask_neg]
            self.head_fn_ = self._fit_head(self._make_head(), X[mask_neg], err_fn, g_neg)
            self.fn_fallback_ = False
        else:
            self.head_fn_ = self.head_err_
            self.fn_fallback_ = True

        return self

    def predict_error_risk(self, features: np.ndarray) -> np.ndarray:
        return self.head_err_.predict_proba(np.asarray(features, dtype=np.float64))

    def predict_fp_risk(self, features: np.ndarray) -> np.ndarray:
        return self.head_fp_.predict_proba(np.asarray(features, dtype=np.float64))

    def predict_fn_risk(self, features: np.ndarray) -> np.ndarray:
        return self.head_fn_.predict_proba(np.asarray(features, dtype=np.float64))

    def predict_conditional_risk(self, features: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        X = np.asarray(features, dtype=np.float64)
        yp = np.asarray(y_pred, dtype=int)
        r_fp = self.predict_fp_risk(X)
        r_fn = self.predict_fn_risk(X)
        return np.where(yp == 1, r_fp, r_fn)

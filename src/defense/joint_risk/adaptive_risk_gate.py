"""J4: Source-Only Adaptive Baseline Protection Gate."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


class AdaptiveRiskGate:
    """Blends R_single and R_fusion via source-learned alpha(x), falling back to R_single if AURC degrades."""

    def __init__(self, min_source_gain: float = 0.0) -> None:
        self.min_source_gain = float(min_source_gain)
        self.fallback_to_single_ = False
        self.alpha_const_ = 0.0

    def fit(
        self,
        r_single_val: np.ndarray,
        r_fusion_val: np.ndarray,
        errors_val: np.ndarray,
        aurc_fn,
    ) -> "AdaptiveRiskGate":
        rs = np.asarray(r_single_val, dtype=np.float64)
        rf = np.asarray(r_fusion_val, dtype=np.float64)
        err = np.asarray(errors_val, dtype=int)

        aurc_s = aurc_fn(err, rs)
        best_alpha = 0.0
        best_aurc = aurc_s
        for a in np.linspace(0.0, 1.0, 21):
            blend = (1.0 - a) * rs + a * rf
            val = aurc_fn(err, blend)
            if val < best_aurc:
                best_aurc = val
                best_alpha = float(a)

        if aurc_s - best_aurc <= self.min_source_gain or best_alpha == 0.0:
            self.fallback_to_single_ = True
            self.alpha_const_ = 0.0
            self.gate_model_ = None
        else:
            self.fallback_to_single_ = False
            self.alpha_const_ = best_alpha
            # Learn smooth sample-level gate when fusion improves source AURC
            target = (np.abs(rf - err) < np.abs(rs - err)).astype(int)
            if len(np.unique(target)) >= 2:
                self.gate_model_ = LogisticRegression(C=0.5, max_iter=200).fit(
                    np.column_stack([rs, rf]), target
                )
            else:
                self.gate_model_ = None
        return self

    def predict(self, r_single: np.ndarray, r_fusion: np.ndarray) -> np.ndarray:
        rs = np.asarray(r_single, dtype=np.float64)
        rf = np.asarray(r_fusion, dtype=np.float64)
        if self.fallback_to_single_:
            return rs
        if self.gate_model_ is not None:
            alpha = np.clip(self.gate_model_.predict_proba(np.column_stack([rs, rf]))[:, 1], 0.0, self.alpha_const_)
        else:
            alpha = np.full(len(rs), self.alpha_const_, dtype=np.float64)
        return (1.0 - alpha) * rs + alpha * rf

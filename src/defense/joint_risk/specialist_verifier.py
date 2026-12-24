"""Optional Secondary Specialist Verifier (J16 extended architecture)."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier


class SpecialistVerifier:
    """Secondary ExtraTrees verifier trained on source-only hard/flagged OOF examples."""

    def __init__(self, n_estimators: int = 60, max_depth: int = 8, random_state: int = 42) -> None:
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.random_state = int(random_state)
        self.fitted_ = False

    def fit(self, X_src: np.ndarray, y_src: np.ndarray, hard_mask: np.ndarray) -> "SpecialistVerifier":
        mask = np.asarray(hard_mask, dtype=bool)
        X_sub = np.asarray(X_src, dtype=np.float64)[mask]
        y_sub = np.asarray(y_src, dtype=int)[mask]
        if len(X_sub) < 20 or len(np.unique(y_sub)) < 2:
            X_sub = np.asarray(X_src, dtype=np.float64)
            y_sub = np.asarray(y_src, dtype=int)
        if len(np.unique(y_sub)) < 2:
            self.fitted_ = False
            return self
        self.clf_ = ExtraTreesClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            class_weight="balanced",
            random_state=self.random_state,
            n_jobs=1,
        ).fit(X_sub, y_sub)
        self.fitted_ = True
        return self

    def verify(
        self,
        X: np.ndarray,
        y_pred_base: np.ndarray,
        accept_mask: np.ndarray,
        confidence_margin: float = 0.25,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Re-evaluate rejected flows; recover confident decisions while leaving uncertain ones for Inspect."""
        yp = np.asarray(y_pred_base, dtype=int).copy()
        acc = np.asarray(accept_mask, dtype=bool).copy()
        if not self.fitted_:
            return yp, acc
        rejected = ~acc
        if not rejected.any():
            return yp, acc
        probs = self.clf_.predict_proba(np.asarray(X, dtype=np.float64)[rejected])[:, 1]
        confident_ben = probs <= (0.5 - confidence_margin)
        confident_att = probs >= (0.5 + confidence_margin)
        rej_idx = np.where(rejected)[0]
        for local_i, global_i in enumerate(rej_idx):
            if confident_ben[local_i]:
                yp[global_i] = 0
                acc[global_i] = True
            elif confident_att[local_i]:
                yp[global_i] = 1
                acc[global_i] = True
        return yp, acc

"""Protocol-specific Mixture of Experts classifier (Phase 5)."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


class ProtocolExpertClassifier:
    """Routes flows to dedicated TCP / UDP / ICMP experts with Global fallback."""

    def __init__(self, min_samples: int = 100, max_iter: int = 120, random_state: int = 42) -> None:
        self.min_samples = min_samples
        self.max_iter = max_iter
        self.random_state = random_state
        self.global_clf_: HistGradientBoostingClassifier | None = None
        self.experts_: dict[int, HistGradientBoostingClassifier] = {}

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        proto_id: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "ProtocolExpertClassifier":
        """proto_id: 0=TCP, 1=UDP, 2=ICMP, 3=OTHER."""
        self.global_clf_ = HistGradientBoostingClassifier(
            max_iter=self.max_iter,
            max_depth=8,
            early_stopping=True,
            class_weight="balanced" if sample_weight is None else None,
            random_state=self.random_state,
        )
        self.global_clf_.fit(X, y, sample_weight=sample_weight)

        self.experts_ = {}
        for pid in (0, 1, 2):
            mask = proto_id == pid
            if int(mask.sum()) >= self.min_samples and len(np.unique(y[mask])) >= 2:
                clf = HistGradientBoostingClassifier(
                    max_iter=self.max_iter,
                    max_depth=8,
                    early_stopping=True,
                    class_weight="balanced" if sample_weight is None else None,
                    random_state=self.random_state,
                )
                sw = sample_weight[mask] if sample_weight is not None else None
                part = X[mask]
                empty = np.isnan(part).all(axis=0)
                if empty.any():  # sklearn cannot bin an all-missing column; a constant is never split on
                    part[:, empty] = 0.0
                clf.fit(part, y[mask], sample_weight=sw)
                self.experts_[pid] = clf
        return self

    def predict_proba(self, X: np.ndarray, proto_id: np.ndarray) -> np.ndarray:
        if self.global_clf_ is None:
            raise RuntimeError("ProtocolExpertClassifier must be fitted first.")
        probs = self.global_clf_.predict_proba(X)[:, 1].astype(np.float64)
        for pid, clf in self.experts_.items():
            mask = proto_id == pid
            if np.any(mask):
                probs[mask] = clf.predict_proba(X[mask])[:, 1]
        return np.column_stack([1.0 - probs, probs])

"""GroupDRO subgroup-reweighted training wrapper (Phase 6)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import log_loss

from src.models.protocol_experts import ProtocolExpertClassifier


class GroupDROProtocolExperts:
    """Iterative exponentiated-gradient GroupDRO over source protocol/traffic subgroups."""

    def __init__(self, eta: float = 0.05, rounds: int = 4, random_state: int = 42) -> None:
        self.eta = eta
        self.rounds = rounds
        self.random_state = random_state
        self.model_: ProtocolExpertClassifier | None = None
        self.group_weights_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, proto_id: np.ndarray, groups: np.ndarray) -> "GroupDROProtocolExperts":
        uniq_g = np.unique(groups)
        n_g = len(uniq_g)
        wg = np.full(n_g, 1.0 / max(1, n_g), dtype=np.float64)

        # Base class-balanced sample weights so minority classes aren't drowned out
        n_pos = max(1, int((y == 1).sum()))
        n_neg = max(1, int((y == 0).sum()))
        cls_w = np.where(y == 1, len(y) / (2.0 * n_pos), len(y) / (2.0 * n_neg))

        best_model = None
        for r in range(self.rounds):
            sw = np.ones(len(y), dtype=np.float64)
            for idx, g_val in enumerate(uniq_g):
                sw[groups == g_val] = wg[idx] * n_g
            sw = sw * cls_w

            model = ProtocolExpertClassifier(max_iter=100, random_state=self.random_state + r)
            model.fit(X, y, proto_id, sample_weight=sw)
            p = np.clip(model.predict_proba(X, proto_id)[:, 1], 1e-6, 1.0 - 1e-6)

            losses = np.empty(n_g, dtype=np.float64)
            for idx, g_val in enumerate(uniq_g):
                m = groups == g_val
                if len(np.unique(y[m])) >= 2:
                    losses[idx] = float(log_loss(y[m], p[m]))
                else:
                    losses[idx] = float(np.mean(-np.log(np.where(y[m] == 1, p[m], 1.0 - p[m]))))
            wg = wg * np.exp(self.eta * np.clip(losses, 0.0, 5.0))
            wg = wg / np.sum(wg)
            best_model = model

        self.model_ = best_model
        self.group_weights_ = wg
        return self

    def predict_proba(self, X: np.ndarray, proto_id: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("GroupDROProtocolExperts must be fitted first.")
        return self.model_.predict_proba(X, proto_id)

"""J1: Multi-View Consistency Engine (V1..V7) with source-ECDF normalization."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler


def _ecdf_transform(cal_vals: np.ndarray, vals: np.ndarray) -> np.ndarray:
    c = np.sort(np.asarray(cal_vals, dtype=np.float64))
    if len(c) == 0:
        return np.zeros(len(vals), dtype=np.float64)
    idx = np.searchsorted(c, np.asarray(vals, dtype=np.float64), side="right")
    return np.clip(idx / float(len(c)), 0.0, 1.0)


class MultiViewConsistencyEngine:
    """Computes V1..V7 consistency signals strictly from source partitions."""

    def __init__(
        self,
        pca_max_components: int = 3,
        ae_hidden_dim: int = 4,
        ae_noise_std: float = 0.10,
        iforest_estimators: int = 64,
        noise_perturb_std: float = 0.02,
        random_state: int = 42,
    ) -> None:
        self.pca_max_components = int(pca_max_components)
        self.ae_hidden_dim = int(ae_hidden_dim)
        self.ae_noise_std = float(ae_noise_std)
        self.iforest_estimators = int(iforest_estimators)
        self.noise_perturb_std = float(noise_perturb_std)
        self.random_state = int(random_state)

    def fit(
        self,
        X_train_benign: np.ndarray,
        X_cal_benign: np.ndarray,
        clf=None,
        proto_train: np.ndarray | None = None,
    ) -> "MultiViewConsistencyEngine":
        rng = np.random.default_rng(self.random_state)
        X_tr = np.asarray(X_train_benign, dtype=np.float64)
        X_ca = np.asarray(X_cal_benign, dtype=np.float64) if len(X_cal_benign) > 5 else X_tr

        self.scaler_ = RobustScaler()
        Z_tr = self.scaler_.fit_transform(X_tr)
        Z_ca = self.scaler_.transform(X_ca)

        # V1: Benign PCA residual
        d = Z_tr.shape[1]
        k = max(1, min(self.pca_max_components, d - 1, len(Z_tr) - 1))
        self.pca_ = PCA(n_components=k, random_state=self.random_state).fit(Z_tr)

        # V2: Shrinkage Mahalanobis distance
        self.lw_ = LedoitWolf().fit(Z_tr)

        # V3: Denoising Autoencoder (MLPRegressor on noisy -> clean)
        Z_noisy = Z_tr + rng.normal(0.0, self.ae_noise_std, size=Z_tr.shape)
        self.ae_ = MLPRegressor(
            hidden_layer_sizes=(max(2, self.ae_hidden_dim),),
            max_iter=150,
            early_stopping=True,
            n_iter_no_change=10,
            random_state=self.random_state,
        ).fit(Z_noisy, Z_tr)

        # V4: Isolation Forest
        self.iforest_ = IsolationForest(
            n_estimators=self.iforest_estimators,
            random_state=self.random_state,
            n_jobs=1,
        ).fit(Z_tr)

        # V5: Protocol-conditional centroids (or global fallback)
        self.proto_means_: dict[int, np.ndarray] = {}
        self.global_mean_ = np.mean(Z_tr, axis=0)
        if proto_train is not None and len(proto_train) == len(Z_tr):
            p_arr = np.asarray(proto_train, dtype=int)
            for pv in np.unique(p_arr):
                sub = Z_tr[p_arr == pv]
                if len(sub) >= 10:
                    self.proto_means_[int(pv)] = np.mean(sub, axis=0)

        self.clf_ = clf
        raw_ca = self._raw_views(X_ca, proto=None)
        self.cal_refs_ = [np.sort(raw_ca[:, j]) for j in range(raw_ca.shape[1])]
        self.weights_ = np.ones(7, dtype=np.float64) / 7.0
        return self

    def _raw_views(self, X: np.ndarray, proto: np.ndarray | None = None) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        Z = self.scaler_.transform(X_arr)
        n = len(Z)

        # V1: PCA residual
        rec_pca = self.pca_.inverse_transform(self.pca_.transform(Z))
        v1 = np.sum((Z - rec_pca) ** 2, axis=1)

        # V2: Mahalanobis distance
        v2 = self.lw_.mahalanobis(Z)

        # V3: Denoising AE residual
        rec_ae = self.ae_.predict(Z)
        v3 = np.sum((Z - rec_ae) ** 2, axis=1)

        # V4: IsolationForest negated score_samples (higher = more anomalous)
        v4 = -self.iforest_.score_samples(Z)

        # V5: Protocol-conditional L2 distance
        if proto is not None and len(proto) == n and self.proto_means_:
            p_arr = np.asarray(proto, dtype=int)
            v5 = np.empty(n, dtype=np.float64)
            for i in range(n):
                c = self.proto_means_.get(int(p_arr[i]), self.global_mean_)
                v5[i] = float(np.sum((Z[i] - c) ** 2))
        else:
            v5 = np.sum((Z - self.global_mean_) ** 2, axis=1)

        # V6 & V7: Ensemble disagreement & perturbation stability
        if self.clf_ is not None and hasattr(self.clf_, "estimators_"):
            # Sample up to 25 trees for speed
            ests = self.clf_.estimators_[:25]
            tree_probs = np.column_stack([e.predict_proba(X_arr)[:, 1] for e in ests])
            v6 = np.std(tree_probs, axis=1)
            rng = np.random.default_rng(self.random_state)
            Xp = X_arr + rng.normal(0.0, self.noise_perturb_std, size=X_arr.shape)
            p_base = self.clf_.predict_proba(X_arr)[:, 1]
            p_pert = self.clf_.predict_proba(Xp)[:, 1]
            v7 = np.abs(p_base - p_pert)
        elif self.clf_ is not None:
            rng = np.random.default_rng(self.random_state)
            Xp = X_arr + rng.normal(0.0, self.noise_perturb_std, size=X_arr.shape)
            p_base = self.clf_.predict_proba(X_arr)[:, 1]
            p_pert = self.clf_.predict_proba(Xp)[:, 1]
            v6 = np.abs(p_base - 0.5) * 0.0
            v7 = np.abs(p_base - p_pert)
        else:
            v6 = np.zeros(n, dtype=np.float64)
            v7 = np.zeros(n, dtype=np.float64)

        return np.column_stack([v1, v2, v3, v4, v5, v6, v7])

    def transform_views(self, X: np.ndarray, proto: np.ndarray | None = None) -> np.ndarray:
        raw = self._raw_views(X, proto=proto)
        normed = np.column_stack([_ecdf_transform(self.cal_refs_[j], raw[:, j]) for j in range(7)])
        return normed

    def fit_weights(self, X_val: np.ndarray, errors_val: np.ndarray, aurc_fn, proto_val: np.ndarray | None = None) -> np.ndarray:
        V = self.transform_views(X_val, proto=proto_val)
        err = np.asarray(errors_val, dtype=np.float64)

        def loss(w: np.ndarray) -> float:
            w_pos = np.maximum(w, 0.0)
            s = w_pos.sum()
            w_norm = w_pos / s if s > 0 else np.ones(7) / 7.0
            return aurc_fn(err, V @ w_norm)

        res = minimize(
            loss,
            x0=np.ones(7) / 7.0,
            bounds=[(0.0, 1.0)] * 7,
            method="Powell",
            options={"maxiter": 80},
        )
        w = np.maximum(res.x, 0.0)
        self.weights_ = w / w.sum() if w.sum() > 0 else np.ones(7) / 7.0
        return self.weights_

    def score(self, X: np.ndarray, proto: np.ndarray | None = None) -> np.ndarray:
        V = self.transform_views(X, proto=proto)
        return np.clip(V @ self.weights_, 0.0, 1.0)

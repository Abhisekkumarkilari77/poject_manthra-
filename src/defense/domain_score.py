"""Domain unfamiliarity signals D(x): k-NN distance and optional Autoencoder (Gap 2)."""

import numpy as np
from sklearn.neighbors import NearestNeighbors
from src.utils.leakage import DataSplit, require_source

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None


class KNNDomainScore:
    """Distance to source-train reference set, normalized using source-val 99th percentile."""

    def __init__(self, k: int = 5, max_ref: int = 50_000, seed: int = 42):
        self.k = k
        self.max_ref = max_ref
        self.seed = seed
        self.nn = None
        self.scale = 1.0

    def fit(self, s_train: DataSplit, s_val: DataSplit):
        require_source(s_train, "domain_ref_fit")
        require_source(s_val, "domain_norm_fit")
        rng = np.random.default_rng(self.seed)
        X = np.asarray(s_train.X, dtype=np.float32)
        n_ref = min(self.max_ref, len(X))
        idx = rng.choice(len(X), n_ref, replace=False)
        # A tree index keeps the bounded laptop workflow practical and avoids
        # joblib worker creation in restricted environments.
        self.nn = NearestNeighbors(
            n_neighbors=min(self.k, n_ref), algorithm="kd_tree", n_jobs=1
        ).fit(X[idx])
        d_val = self._raw(np.asarray(s_val.X, dtype=np.float32))
        self.scale = float(np.quantile(d_val, 0.99) + 1e-12)
        return self

    def _raw(self, X: np.ndarray) -> np.ndarray:
        dists, _ = self.nn.kneighbors(X)
        return dists.mean(axis=1)

    def score(self, X) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        return np.clip(self._raw(X_arr) / self.scale, 0.0, 1.0).astype(np.float32)


class _AutoEncoder(nn.Module if nn is not None else object):
    def __init__(self, d: int, z: int = 8):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, z))
        self.dec = nn.Sequential(nn.Linear(z, 32), nn.ReLU(), nn.Linear(32, d))

    def forward(self, x):
        return self.dec(self.enc(x))


class AEDomainScore:
    """Optional DL domain unfamiliarity via source-benign Autoencoder reconstruction error."""

    def __init__(self, latent_dim: int = 8, epochs: int = 30, lr: float = 1e-3, bs: int = 512, seed: int = 42):
        if torch is None:
            raise ImportError("PyTorch ('torch') is required for AEDomainScore.")
        self.latent_dim = latent_dim
        self.epochs = epochs
        self.lr = lr
        self.bs = bs
        self.seed = seed
        self.m = None
        self.scale = 1.0

    def fit(self, s_train: DataSplit, s_val: DataSplit):
        require_source(s_train, "ae_domain_fit")
        require_source(s_val, "ae_domain_norm_fit")
        torch.manual_seed(self.seed)
        X_arr = np.asarray(s_train.X, dtype=np.float32)
        ben = X_arr[s_train.y == 0]
        if len(ben) == 0:
            ben = X_arr
        Xt = torch.tensor(ben, dtype=torch.float32)
        self.m = _AutoEncoder(Xt.shape[1], z=self.latent_dim)
        opt = torch.optim.Adam(self.m.parameters(), lr=self.lr)
        self.m.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), self.bs):
                b = Xt[perm[i : i + self.bs]]
                opt.zero_grad()
                loss = ((self.m(b) - b) ** 2).mean()
                loss.backward()
                opt.step()
        self.m.eval()
        self.scale = float(np.quantile(self._raw(np.asarray(s_val.X, dtype=np.float32)), 0.99) + 1e-12)
        return self

    def _raw(self, X: np.ndarray) -> np.ndarray:
        self.m.eval()
        with torch.no_grad():
            tx = torch.tensor(X, dtype=torch.float32)
            return ((self.m(tx) - tx) ** 2).mean(dim=1).numpy()

    def score(self, X) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        return np.clip(self._raw(X_arr) / self.scale, 0.0, 1.0).astype(np.float32)

"""PyTorch MLP baseline for tabular intrusion detection (Phase 6)."""

import numpy as np
from src.utils.leakage import DataSplit, require_source

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None


def _require_torch():
    if torch is None:
        raise ImportError(
            "PyTorch ('torch') is required for DL models. Install via `pip install -r requirements.txt`."
        )


class MLP(nn.Module if nn is not None else object):
    """Lightweight feedforward network returning attack logits."""

    def __init__(self, d_in: int, hidden: tuple[int, ...] = (128, 64), p: float = 0.2):
        _require_torch()
        super().__init__()
        layers = []
        d = d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(p)]
            d = h
        layers += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(
    s_train: DataSplit,
    s_val: DataSplit,
    hidden: tuple[int, ...] = (128, 64),
    dropout: float = 0.2,
    epochs: int = 40,
    lr: float = 1e-3,
    bs: int = 512,
    patience: int = 5,
    seed: int = 42,
    device: str = "cpu",
):
    """Train weighted-BCE MLP on source_train with early stopping on source_val."""
    _require_torch()
    require_source(s_train, "train_mlp")
    require_source(s_val, "early_stop_mlp")
    torch.manual_seed(seed)

    Xt = torch.tensor(np.asarray(s_train.X), dtype=torch.float32, device=device)
    yt = torch.tensor(s_train.y, dtype=torch.float32, device=device)
    Xv = torch.tensor(np.asarray(s_val.X), dtype=torch.float32, device=device)
    yv = torch.tensor(s_val.y, dtype=torch.float32, device=device)

    pos_count = yt.sum().clamp(min=1.0)
    pos_w = (len(yt) - pos_count) / pos_count
    model = MLP(Xt.shape[1], hidden=hidden, p=dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    best_loss = float("inf")
    bad_epochs = 0
    best_state = {k: v.clone() for k, v in model.state_dict().items()}

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), device=device)
        for i in range(0, len(Xt), bs):
            b = perm[i : i + bs]
            opt.zero_grad()
            loss = lossf(model(Xt[b]), yt[b])
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(lossf(model(Xv), yv).item())
        if val_loss < best_loss - 1e-6:
            best_loss = val_loss
            bad_epochs = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model


def mlp_proba(model, X, device: str = "cpu") -> np.ndarray:
    """Return calibrated-scale sigmoid probabilities P(attack) for MLP."""
    _require_torch()
    model.eval()
    with torch.no_grad():
        tx = torch.tensor(np.asarray(X), dtype=torch.float32, device=device)
        return torch.sigmoid(model(tx)).cpu().numpy()


class TorchClassifierWrapper:
    """Sklearn-compatible wrapper providing predict_proba/predict for PyTorch MLP."""

    def __init__(self, model, device: str = "cpu"):
        self.model = model
        self.device = device

    def predict_proba(self, X) -> np.ndarray:
        p1 = mlp_proba(self.model, X, device=self.device)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X) -> np.ndarray:
        return (mlp_proba(self.model, X, device=self.device) >= 0.5).astype(int)

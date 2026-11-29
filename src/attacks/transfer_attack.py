"""Transfer-based black-box attack using a PyTorch MLP substitute (Gap 4)."""

import numpy as np
from src.attacks.attack_evaluation import (
    outcome,
    project_and_round,
    recompute_derived,
)
from src.models.dl_models import MLP

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None


def train_substitute(
    attacker_raw,
    system,
    Q: int,
    cols_all: list[str],
    seed: int = 42,
    epochs: int = 60,
):
    """Query deployed system on Q attacker-chosen flows to train a PyTorch MLP substitute."""
    if torch is None:
        raise ImportError("PyTorch ('torch') is required for transfer attacks.")
    rng = np.random.default_rng(seed)
    n_pick = min(Q, len(attacker_raw))
    idx = rng.choice(len(attacker_raw), n_pick, replace=False)
    Xa = attacker_raw.iloc[idx]
    y = system.decide(Xa)["label"]

    X_num = Xa[cols_all].astype(float)
    mu = X_num.mean()
    sd = X_num.std().replace(0.0, 1.0).fillna(1.0)
    Xt = torch.tensor(((X_num - mu) / sd).to_numpy(), dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)

    torch.manual_seed(seed)
    m = MLP(Xt.shape[1], hidden=(32, 16), p=0.1)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    m.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(m(Xt), yt)
        loss.backward()
        opt.step()
    m.eval()
    return m, mu, sd, int(n_pick)


def fgsm_on_substitute(
    m,
    mu,
    sd,
    x_row,
    cols_all: list[str],
    controllable: list[str],
    eps: float = 0.3,
):
    """Craft single FGSM perturbation on the substitute pushing toward benign (logit < 0)."""
    x_vals = x_row[cols_all].to_numpy(dtype=np.float32)
    x_norm = (x_vals - mu.to_numpy(dtype=np.float32)) / sd.to_numpy(dtype=np.float32)
    x = torch.tensor(x_norm, dtype=torch.float32, requires_grad=True)
    m(x.unsqueeze(0)).sum().backward()
    mask = torch.tensor([c in controllable for c in cols_all], dtype=torch.float32)
    x_adv = x.detach() - eps * x.grad.sign() * mask
    out = x_row.copy()
    out[cols_all] = x_adv.numpy() * sd.to_numpy(dtype=np.float32) + mu.to_numpy(dtype=np.float32)
    return out


def transfer_attack(
    system,
    sub_bundle,
    x0,
    cols_all: list[str],
    controllable: list[str],
    bounds: dict,
    validator_fn,
    eps: float = 0.5,
) -> dict:
    """Craft adversarial example on substitute, project/validate, then query target ONCE."""
    m, mu, sd = sub_bundle[:3]
    cand = fgsm_on_substitute(m, mu, sd, x0, cols_all, controllable, eps=eps)
    cand = project_and_round(cand, controllable, bounds)
    cdf = recompute_derived(cand.to_frame().T)
    if not validator_fn(cdf):
        return {
            "success": False,
            "queries": 1,
            "valid": 0,
            "invalid": 1,
            "x": cand,
            "flagged_inspect": True,
        }
    lab, acc, _ = outcome(system, cdf)
    return {
        "success": bool(lab == 0 and acc),
        "queries": 1,
        "valid": 1,
        "invalid": 0,
        "x": cand,
        "flagged_inspect": not acc,
    }

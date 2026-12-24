"""Transfer-based black-box attack using a source-only MLP substitute (Gap 4).

Key fix: surrogate is trained on SOURCE training data with source labels,
NOT on target attacker pool. This prevents target-data leakage into the
surrogate training process.

Source-only surrogate training rows and runtime are reported separately.
Deployed-model queries (target evaluation) are recorded via qb.record_deployed_query().
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.attacks.attack_evaluation import (
    is_successful_evasion,
    is_valid_flow,
    outcome,
    project_and_round,
    recompute_derived,
)
from src.attacks.query_budget import QueryBudget

try:
    import torch
    import torch.nn as nn
    from src.models.dl_models import MLP
    _TORCH = True
except ImportError:
    _TORCH = False


def train_substitute_on_source(
    source_X: np.ndarray,
    source_y: np.ndarray,
    seed: int = 42,
    epochs: int = 60,
    max_samples: int = 2000,
) -> tuple:
    """Train a lightweight MLP surrogate on SOURCE data only.

    Returns (model, mu, sd, n_samples_used).
    Source labels are used directly — no deployed-model queries needed.
    """
    if not _TORCH:
        raise ImportError("PyTorch ('torch') is required for transfer attacks.")

    rng = np.random.default_rng(seed)
    n = min(max_samples, len(source_X))
    idx = rng.choice(len(source_X), n, replace=False)
    X_sub = np.asarray(source_X[idx], dtype=np.float64)
    y_sub = np.asarray(source_y[idx], dtype=np.float32)

    mu = X_sub.mean(axis=0)
    sd = X_sub.std(axis=0)
    sd[sd == 0] = 1.0
    X_norm = (X_sub - mu) / sd

    Xt = torch.tensor(X_norm, dtype=torch.float32)
    yt = torch.tensor(y_sub, dtype=torch.float32)

    torch.manual_seed(seed)
    m = MLP(Xt.shape[1], hidden=(32, 16), p=0.1)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    m.train()
    for _ in range(epochs):
        opt.zero_grad()
        nn.functional.binary_cross_entropy_with_logits(m(Xt), yt).backward()
        opt.step()
    m.eval()
    return m, mu, sd, int(n)


def fgsm_on_substitute(
    m,
    mu: np.ndarray,
    sd: np.ndarray,
    x_row: pd.Series,
    cols_all: list[str],
    controllable: list[str],
    eps: float = 0.3,
) -> pd.Series:
    """Craft single FGSM perturbation on the substitute pushing toward benign (logit < 0)."""
    x_vals = x_row[cols_all].to_numpy(dtype=np.float32)
    x_norm = (x_vals - mu.astype(np.float32)) / sd.astype(np.float32)
    x = torch.tensor(x_norm, dtype=torch.float32, requires_grad=True)
    m(x.unsqueeze(0)).sum().backward()
    mask = torch.tensor([c in controllable for c in cols_all], dtype=torch.float32)
    x_adv = x.detach() - eps * x.grad.sign() * mask
    out = x_row.copy()
    out[cols_all] = x_adv.numpy() * sd.astype(np.float32) + mu.astype(np.float32)
    return out


def transfer_attack(
    system,
    sub_bundle: tuple,
    x0: pd.Series,
    cols_all: list[str],
    controllable: list[str],
    bounds: dict,
    validator_fn,
    qb: QueryBudget,
    eps: float = 0.5,
) -> dict:
    """Craft adversarial example on source-trained substitute, validate, query target once.

    Budget accounting:
      - One attempt is consumed regardless of validity.
      - One deployed query is recorded only if the perturbation is valid.
    """
    m, mu, sd = sub_bundle[:3]

    # Consume one budget slot before any validity check
    qb.begin_attempt()

    cand = fgsm_on_substitute(m, mu, sd, x0, cols_all, controllable, eps=eps)
    cand = project_and_round(cand, controllable, bounds)
    cdf = recompute_derived(cand.to_frame().T)

    if not validator_fn(cdf):
        qb.record_invalid()
        qb.validate()
        return {
            "success": False,
            "queries": qb.deployed_queries,
            "valid": qb.valid,
            "invalid": qb.invalid,
            "budget_accounting": qb.to_dict(),
            "x": cand,
            "flagged_inspect": True,
        }

    qb.record_valid()
    qb.record_deployed_query()
    qb.validate()
    lab, acc, _ = outcome(system, cdf)

    return {
        "success": is_successful_evasion(lab, acc),
        "queries": qb.deployed_queries,
        "valid": qb.valid,
        "invalid": qb.invalid,
        "budget_accounting": qb.to_dict(),
        "x": cand,
        "flagged_inspect": not acc,
    }


# ---------------------------------------------------------------------------
# Legacy interface kept for backward compatibility with run_pair.py
# ---------------------------------------------------------------------------

def train_substitute(attacker_raw, system, Q: int, cols_all: list[str], seed: int = 42, epochs: int = 60):
    """Legacy: queries deployed system on Q flows. Use train_substitute_on_source for new code."""
    if not _TORCH:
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
        nn.functional.binary_cross_entropy_with_logits(m(Xt), yt).backward()
        opt.step()
    m.eval()
    return m, mu.to_numpy(), sd.to_numpy(), int(n_pick)

"""Deterministic cohort sampling and provenance for Gap 5 mixed-class evaluation."""

from __future__ import annotations

import numpy as np


def sample_mixed_cohort(
    y: np.ndarray,
    n_total: int = 500,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, int]]:
    """Sample balanced (50/50) benign + attack indices deterministically without replacement."""
    labels = np.asarray(y, dtype=int)
    rng = np.random.default_rng(seed)
    half = n_total // 2
    ben_idx = np.flatnonzero(labels == 0)
    atk_idx = np.flatnonzero(labels == 1)

    n_ben = min(half, len(ben_idx))
    n_atk = min(n_total - n_ben, len(atk_idx))

    sel_ben = rng.choice(ben_idx, n_ben, replace=False) if n_ben > 0 else np.array([], dtype=int)
    sel_atk = rng.choice(atk_idx, n_atk, replace=False) if n_atk > 0 else np.array([], dtype=int)

    combined = np.concatenate([sel_ben, sel_atk])
    rng.shuffle(combined)
    meta = {
        "requested_total": n_total,
        "sampled_total": int(len(combined)),
        "n_benign": int(n_ben),
        "n_attack": int(n_atk),
        "unique_ids": int(len(np.unique(combined))),
    }
    return combined, meta

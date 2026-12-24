"""Shapley values for any detector, computed the same way for trees and networks (RG05)."""
from __future__ import annotations

import numpy as np


def shapley(score, x, background, permutations: int, seed: int):
    """Permutation-sampling SHAP values. Values plus the returned base equal score(x) exactly."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=np.float32)
    n, d = x.shape
    phi, base = np.zeros((n, d)), 0.0
    for _ in range(max(1, permutations // 2)):
        order, reference = rng.permutation(d), background[rng.integers(len(background))]
        for sequence in (order, order[::-1]):  # antithetic pair
            steps = np.repeat(np.tile(reference, (n, 1))[None], d + 1, axis=0)
            for i, feature in enumerate(sequence):
                steps[i + 1:, :, feature] = x[:, feature]
            value = np.asarray(score(steps.reshape(-1, d))).reshape(d + 1, n)
            for i, feature in enumerate(sequence):
                phi[:, feature] += value[i + 1] - value[i]
            base += value[0, 0]
    runs = 2 * max(1, permutations // 2)
    return phi / runs, base / runs


def rowwise(a, b) -> dict:
    """Mean cosine, Spearman and top-3 overlap between two attribution matrices."""
    from scipy.stats import rankdata
    unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    ra, rb = (rankdata(np.abs(v), axis=1) for v in (a, b))
    spearman = (unit(ra - ra.mean(1, keepdims=True)) * unit(rb - rb.mean(1, keepdims=True))).sum(1)
    ta, tb = (np.argsort(-np.abs(v), axis=1)[:, :3] for v in (a, b))
    return dict(cosine=float((unit(a) * unit(b)).sum(1).mean()), spearman=float(spearman.mean()),
                top3_overlap=float(np.mean([len(set(p) & set(q)) / 3 for p, q in zip(ta, tb)])))

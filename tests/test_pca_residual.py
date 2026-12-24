"""Unit tests for BenignPCAConsistency and GuardedResidualFusion (Gap 2)."""

from __future__ import annotations

import numpy as np

from src.defense.pca_consistency import BenignPCAConsistency
from src.defense.residual_fusion import GuardedResidualFusion


def _aurc(err: np.ndarray, risk: np.ndarray) -> float:
    order = np.argsort(risk, kind="mergesort")
    cum = np.cumsum(err[order]) / np.arange(1, len(err) + 1)
    return float(np.mean(cum))


def test_pca_handles_constant_and_zero_rows() -> None:
    rng = np.random.default_rng(42)
    X_ben = rng.normal(0.0, 1.0, size=(200, 6))
    X_ben[:, 3] = 5.0  # constant column
    pca = BenignPCAConsistency(max_components=3).fit(X_ben)
    assert pca.pca_.n_components_ < 5
    zeros = np.zeros((10, 6))
    scores = pca.score(zeros)
    assert scores.shape == (10,)
    assert np.all(np.isfinite(scores))
    assert np.all((scores >= 0.0) & (scores <= 1.0))


def test_pca_scores_off_subspace_higher() -> None:
    rng = np.random.default_rng(11)
    z = rng.normal(0.0, 1.0, size=(300, 2))
    X_ben = np.column_stack([z, z[:, 0] * 2.0, z[:, 1] * -1.5, z[:, 0] + z[:, 1], z[:, 0] - z[:, 1]])
    pca = BenignPCAConsistency(max_components=2).fit(X_ben)
    in_sub = pca.raw_residual(X_ben[:20]).mean()
    off_sub = pca.raw_residual(X_ben[:20] + np.array([0, 0, 5.0, -5.0, 4.0, -4.0])).mean()
    assert off_sub > in_sub * 10.0


def test_guarded_fusion_deterministic_and_bounded() -> None:
    rng = np.random.default_rng(22)
    d = rng.uniform(0.0, 1.0, size=300)
    u = rng.uniform(0.0, 1.0, size=300)
    v = rng.uniform(0.0, 1.0, size=300)
    err = ((0.6 * d + 0.4 * u + rng.normal(0, 0.1, 300)) > 0.55).astype(int)
    f = GuardedResidualFusion().fit(d, u, v, err, _aurc)
    r1 = f.predict_risk(d, u, v)
    r2 = f.predict_risk(d, u, v)
    assert np.allclose(r1, r2)
    assert np.all((r1 >= 0.0) & (r1 <= 1.0))

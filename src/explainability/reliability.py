"""Four-dimensional SHAP reliability evaluation: Fidelity, Stability, Consistency, Robustness (Gap 5)."""

import numpy as np
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors


def numerical_additivity(
    original_probability: np.ndarray,
    background_probability: np.ndarray,
    shap_values: np.ndarray,
) -> dict:
    """Return signed and absolute numerical additivity errors for SHAP outputs."""
    original = np.asarray(original_probability, dtype=float)
    background = np.asarray(background_probability, dtype=float)
    phi = np.asarray(shap_values, dtype=float)
    if phi.ndim != 2 or original.shape != background.shape:
        raise ValueError("Probabilities and SHAP array shapes must align")
    if len(original) != len(phi):
        raise ValueError("Probability and SHAP sample counts must align")
    signed = original - (background + phi.sum(axis=1))
    return {
        "additivity_mean_error": float(signed.mean()),
        "additivity_max_error": float(np.abs(signed).max()),
        "additivity_rmse": float(np.sqrt(np.mean(signed ** 2))),
    }


def model_randomisation_cosine(
    original_phi: np.ndarray,
    randomised_phi: np.ndarray,
) -> dict:
    """Measure whether explanations remain aligned after model randomisation."""
    original = np.asarray(original_phi, dtype=float)
    randomised = np.asarray(randomised_phi, dtype=float)
    if original.shape != randomised.shape:
        raise ValueError("Original and randomised SHAP arrays must have the same shape")
    value = cosine(original, randomised)
    return {
        "model_randomisation_cosine": float(np.nanmean(value)),
        "model_randomisation_disagreement": float(np.mean(value < 0.5)),
    }


def explanation_reliability_by_correctness(
    correct: np.ndarray,
    reliability_score: np.ndarray,
) -> dict:
    """Summarise reliability discrimination for correct and incorrect decisions."""
    correct = np.asarray(correct, dtype=bool)
    score = np.asarray(reliability_score, dtype=float)
    if len(correct) != len(score):
        raise ValueError("correct and reliability_score must have the same length")
    if not np.isfinite(score).all():
        raise ValueError("Reliability scores must be finite")
    result = {
        "correct_mean": float(score[correct].mean()) if correct.any() else float("nan"),
        "incorrect_mean": float(score[~correct].mean()) if (~correct).any() else float("nan"),
    }
    return result


def topk(phi: np.ndarray, k: int) -> np.ndarray:
    """Return indices of top-k absolute SHAP attributions per sample."""
    k = min(k, phi.shape[1])
    return np.argsort(-np.abs(phi), axis=1)[:, :k]


def overlap_at_k(phi_a: np.ndarray, phi_b: np.ndarray, k: int = 5) -> np.ndarray:
    """Compute per-sample Jaccard-style Top-K feature overlap in [0, 1]."""
    k_eff = min(k, phi_a.shape[1])
    A, B = topk(phi_a, k_eff), topk(phi_b, k_eff)
    return np.array([len(set(a) & set(b)) / k_eff for a, b in zip(A, B)], dtype=float)


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity between explanation vectors."""
    num = (a * b).sum(axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12
    return num / den


def rank_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise Spearman rank correlation between explanation vectors."""
    vals = []
    for x, y in zip(a, b):
        if np.all(x == x[0]) or np.all(y == y[0]):
            vals.append(0.0)
        else:
            vals.append(float(spearmanr(x, y)[0]))
    return np.array(vals, dtype=float)


def stability(phi_x: np.ndarray, phi_xp: np.ndarray, k: int = 5) -> dict:
    """Compare explanations between clean inputs x and perturbed inputs x'."""
    return {
        "overlap": float(overlap_at_k(phi_x, phi_xp, k).mean()),
        "cosine": float(cosine(phi_x, phi_xp).mean()),
        "spearman": float(np.nanmean(rank_corr(phi_x, phi_xp))),
    }


def consistency(X: np.ndarray, phi: np.ndarray, n_neighbors: int = 5) -> float:
    """Mean cosine similarity between explanations of k-nearest neighbours."""
    X_arr = np.asarray(X, dtype=np.float32)
    if len(phi) != len(X_arr):
        raise ValueError("Samples and SHAP values must align")
    if len(X_arr) < 2 or n_neighbors < 1:
        return float("nan")
    k_eff = min(n_neighbors, len(X_arr) - 1)
    nn = NearestNeighbors(n_neighbors=k_eff + 1).fit(X_arr)
    idx = nn.kneighbors(X=None, n_neighbors=k_eff, return_distance=False)
    return float(np.mean([cosine(phi, phi[idx[:, j]]).mean() for j in range(k_eff)]))


def deletion_fidelity(
    rf, X: np.ndarray, phi: np.ndarray, bg_mean: np.ndarray, k: int = 3, seed: int = 42
) -> dict:
    """Drop in P(attack) when masking top-k attributed features vs k random features."""
    rng = np.random.default_rng(seed)
    X_arr = np.asarray(X, dtype=np.float32)
    k_eff = min(k, X_arr.shape[1])
    p0 = rf.predict_proba(X_arr)[:, 1]
    Xt, Xr = X_arr.copy(), X_arr.copy()
    T = topk(phi, k_eff)
    for i in range(len(X_arr)):
        Xt[i, T[i]] = bg_mean[T[i]]
        r = rng.choice(X_arr.shape[1], k_eff, replace=False)
        Xr[i, r] = bg_mean[r]
    d_top = np.abs(p0 - rf.predict_proba(Xt)[:, 1])
    d_rand = np.abs(p0 - rf.predict_proba(Xr)[:, 1])
    return {
        "top_drop": float(d_top.mean()),
        "random_drop": float(d_rand.mean()),
        "fidelity_gap": float(d_top.mean() - d_rand.mean()),
    }

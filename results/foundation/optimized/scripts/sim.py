import numpy as np
from scipy.stats import rankdata


def cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    b = np.asarray(b)
    denominator = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.divide(
        (a * b).sum(axis=1),
        denominator,
        out=np.full(len(a), np.nan),
        where=denominator > 0,
    )


def quality(a: np.ndarray, b: np.ndarray) -> dict:
    a = np.abs(np.asarray(a))
    b = np.abs(np.asarray(b))
    i, j = np.triu_indices(a.shape[1], 1)

    a_sign = np.sign(a[:, i] - a[:, j])
    b_sign = np.sign(b[:, i] - b[:, j])
    a_rank = rankdata(a, axis=1)
    b_rank = rankdata(b, axis=1)
    a_top = np.argsort(-a, axis=1)[:, :3]
    b_top = np.argsort(-b, axis=1)[:, :3]

    rank_cosine = cos(
        a_rank - a_rank.mean(axis=1)[:, None],
        b_rank - b_rank.mean(axis=1)[:, None],
    )
    sign_cosine = cos(a_sign, b_sign)

    top3_overlap = (a_top[:, :, None] == b_top[:, None, :]).any(axis=2)
    return {
        "cosine": float(np.nanmean(cos(a, b))),
        "top1": float(np.mean(a_top[:, 0] == b_top[:, 0])),
        "top3": float(np.mean(top3_overlap)),
        "spearman": float(np.nanmean(rank_cosine)),
        "kendall": float(np.nanmean(sign_cosine)),
    }

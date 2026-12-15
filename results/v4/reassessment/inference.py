"""Paired direction-level inference and faithful historical secondary comparisons."""
from itertools import product
import numpy as np
import pandas as pd
from scipy import stats
from common import P, require, complete


def exact(d, tail):
    x = np.round(np.asarray(d, dtype=float), 12)
    require(
        np.isfinite(x).all() and tail in ("greater", "less", "two-sided"),
        "Invalid contrast",
    )
    x = x[x != 0]
    if not len(x):
        return 0.0, 1.0
    ranks = stats.rankdata(abs(x))
    pos = ranks[x > 0].sum()
    # Doubled midranks keep the null distribution integral, including ties.
    mass = np.array([1.0])
    for rank in (2 * ranks).astype(int):
        mass = (np.pad(mass, (rank, 0)) + np.pad(mass, (0, rank))) / 2
    lower = mass[: int(2 * pos) + 1].sum()
    upper = mass[int(2 * pos) :].sum()
    if tail == "two-sided":
        return min(pos, ranks.sum() - pos), min(1.0, 2 * min(lower, upper))
    return pos, upper if tail == "greater" else lower


def holm(frame, n):
    require(len(frame) == n, "Wrong family size")
    out = frame.copy()
    p = out.p_raw.fillna(1).to_numpy()
    require(((p >= 0) & (p <= 1)).all(), "Invalid p")
    order = np.argsort(p)
    adj = np.empty(n)
    adj[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(n, 0, -1)))
    out["p_holm"] = np.where(out.p_raw.isna(), np.nan, adj)
    out["significant_0_05"] = out.p_holm < P["alpha"]
    return out


def directional(pairs, question):
    complete(pairs)
    d = (
        pairs.sort_values(["experiment", "seed"])
        .groupby("experiment")
        .effect.agg(["count", "mean"])
    )
    x = d["mean"].to_numpy()
    valid = bool((d["count"] == len(P["seeds"])).all())
    tail = P[question]["tail"]
    w, p = exact(x, tail) if valid else (np.nan, np.nan)
    lo = hi = np.nan
    if valid:
        # Enumerate the empirical bootstrap of six direction means. This
        # describes sensitivity to direction composition, not site uncertainty.
        draws = x[np.indices([len(x)] * len(x)).reshape(len(x), -1)].mean(axis=0)
        lo, hi = np.quantile(draws, [0.025, 0.975])
    return dict(
        tail=tail,
        unit="direction",
        n_complete=int((d["count"] == 3).sum()),
        n_nonzero=int((np.round(x, 12) != 0).sum()) if valid else np.nan,
        mean_effect=x.mean() if valid else np.nan,
        median_effect=np.median(x) if valid else np.nan,
        direction_lo=lo,
        direction_hi=hi,
        stat=w,
        p_raw=p,
        status="measured" if valid else "incomplete pairs",
        **{name: v["mean"] if v["count"] == 3 else np.nan for name, v in d.iterrows()}
    )


def legacy_contrasts(data, method, endpoint, base, candidate, tail, include_runs=True):
    levels = [
        (
            "direction_means_6pairs",
            data.groupby(["experiment", method])[endpoint].mean().unstack(),
        )
    ]
    if include_runs:
        levels.append(
            (
                "run_level_18runs",
                data.pivot(
                    index=["experiment", "seed"], columns=method, values=endpoint
                ),
            )
        )
    for level, frame in levels:
        diff = (frame[base] - frame[candidate]).dropna()
        if tail == "less":
            diff = -diff
        p = stats.wilcoxon(diff, alternative=tail).pvalue if (diff != 0).any() else 1.0
        yield level, len(diff), float(diff.mean()), float(p)


def independent_enumeration(d):
    r = stats.rankdata(np.abs(d))
    observed = abs(np.sign(d) @ r)
    return np.mean(
        [abs(np.dot(s, r)) >= observed for s in product((-1, 1), repeat=len(d))]
    )

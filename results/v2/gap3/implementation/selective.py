"""Gap 3 V2. Pure selection, scoring and paired inference. No model fitting or file I/O."""
from hashlib import sha256
import math

import numpy as np
import pandas as pd

LEVELS = (70, 80, 90)
SEEDS = (11, 22, 42)
DIRECTIONS = {"E1": ("cic", "unsw"), "E3": ("unsw", "cic")}
METHODS = ("qacs", "confidence", "random")
ALPHA = 0.05


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def group_ids(frame):
    """Use exactly the harmonised values available at inference, excluding labels."""
    groups = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    require(len(np.unique(groups)) == len(frame.drop_duplicates()), "Ambiguous feature groups")
    return groups


def validate_splits(groups, parts):
    indices = np.concatenate(list(parts.values()))
    require(np.array_equal(np.sort(indices), np.arange(len(groups))), "Source row overlap or omission")
    require(all(len(v) > 0 for v in parts.values()), "Empty source partition")
    counts = {k: len(np.unique(groups[v])) for k, v in parts.items()}
    require(sum(counts.values()) == len(np.unique(groups)), "Source group overlap")
    return counts


def eligible(risk, hard):
    return np.isfinite(risk) & ~np.asarray(hard, dtype=bool)


def gate(risk, hard, tau):
    require(np.isfinite(tau), "Nonfinite cutoff")
    return eligible(risk, hard) & (risk <= tau)


def source_cutoffs(risk, hard, groups, *, role):
    """One vote per distinct eligible feature vector. Identical features must score alike."""
    require(role == "source_selection", "Cutoffs require the sealed source selection split")
    require(risk.shape == hard.shape == groups.shape and risk.ndim == 1, "Selection inputs misaligned")
    ok = eligible(risk, hard)
    require(ok.any(), "No eligible calibration rows")
    keys, first, reverse, counts = np.unique(
        groups, return_index=True, return_inverse=True, return_counts=True)
    require(np.array_equal(ok, ok[first][reverse]), "Group eligibility inconsistent")
    require(np.array_equal(risk[ok], risk[first][reverse][ok]), "Group score inconsistent")
    valid = ok[first]
    distinct = np.sort(risk[first[valid]])
    per_row = risk[ok].astype(np.float64)
    thresholds = {}
    for c in LEVELS:
        # Smallest inclusive cutoff reaching the requested equal-group CDF.
        tau = float(distinct[(len(distinct) * c - 1) // 100])
        old = float(np.quantile(per_row, c / 100))
        thresholds[str(c)] = dict(tau=tau, original_tau=old,
            group_mass_accepted=float((distinct <= tau).mean()),
            selection_row_coverage=float(gate(risk, hard, tau).mean()),
            original_selection_row_coverage=float(gate(risk, hard, old).mean()))
    return thresholds, (keys, first, reverse, counts, valid)


def stable_keys(ids, namespace):
    salt = ("QACS-IDS/gap3/v2/" + namespace + "/").encode("ascii")
    return np.fromiter((int.from_bytes(sha256(salt + str(int(i)).encode("ascii")).digest()[:8], "big")
                        for i in ids), dtype=np.uint64, count=len(ids))


def rankings(risk, probability, hard, ids, dataset, seed):
    """Neither targets' labels nor label-derived identities are inputs."""
    require(ids.dtype.kind in "iu" and len(np.unique(ids)) == len(ids), "Invalid or duplicate flow IDs")
    require(risk.shape == probability.shape == hard.shape == ids.shape, "Flow alignment")
    pool = np.flatnonzero(eligible(risk, hard) & np.isfinite(probability))
    require(((probability[pool] >= 0) & (probability[pool] <= 1)).all(), "Invalid probability")
    tie = stable_keys(ids, dataset + "/tie")
    scores = dict(qacs=risk, confidence=1.0 - np.maximum(probability, 1.0 - probability),
                  random=stable_keys(ids, dataset + "/random/" + str(seed)))
    return {k: pool[np.lexsort((ids[pool], tie[pool], value[pool]))] for k, value in scores.items()}


def fixed_mask(order, n, percent):
    require(0 <= percent <= 100 and isinstance(percent, int), "Use an integer percent")
    count = n * percent // 100
    require(count <= len(order), "Insufficient eligible rows for coverage")
    result = np.zeros(n, dtype=bool)
    result[order[:count]] = True
    require(result.sum() == count, "Ranking contains duplicates")
    return result


def divide(a, b):
    return a / b if b else math.nan


def metrics(y, pred, mask):
    require(y.shape == pred.shape == mask.shape and mask.dtype == bool, "Invalid metric inputs")
    require(np.isin(y, (0, 1)).all() and np.isin(pred, (0, 1)).all(), "Expected binary outcomes")
    tn, fp, fn, tp = map(int, np.bincount(2*y[mask].astype(int) + pred[mask], minlength=4))
    n, k = len(mask), int(mask.sum())
    macro = (tn / (2*tn + fp + fn) + tp / (2*tp + fp + fn)
             if tn + fp and tp + fn else math.nan)
    return dict(n_total=n, n_accepted=k, n_inspect=n-k, coverage=divide(k, n),
                inspection_rate=divide(n-k, n), selective_risk=divide(fp+fn, k),
                fpr_accepted=divide(fp, tn+fp), attack_recall_accepted=divide(tp, tp+fn),
                macro_f1=macro, tn=tn, fp=fp, fn=fn, tp=tp)


def curve(wrong, order):
    """Discrete mean over all attainable nonempty prefixes of the eligible ranking."""
    err = wrong[order].astype(int)
    if not len(err):
        return np.empty(0), dict(aurc=math.nan, oracle_aurc=math.nan, e_aurc=math.nan)
    k = np.arange(1, len(err)+1)
    path = err.cumsum() / k
    optimal = np.maximum(0, k - (len(err) - err.sum())) / k
    a, b = float(path.mean()), float(optimal.mean())
    return path, dict(aurc=a, oracle_aurc=b, e_aurc=a-b)


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    out = np.empty_like(p)
    out[order] = np.minimum(1., np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return out


def paired_effect(y, pred, accept, metric, group_index):
    """Group numerator and denominator counts for a fixed mask."""
    subset = accept if metric == "selective_risk" else (accept & (y == 0))
    require(subset.any(), "Undefined statistical endpoint")
    return np.column_stack([np.bincount(group_index, weights=subset & (pred != y)),
                            np.bincount(group_index, weights=subset)])


def bootstrap(experiment, matrices, draws=1999):
    """Paired percentile CIs and centered two-sided bootstrap tails on locked masks.
    Each draw resamples whole duplicate groups once jointly across methods and seeds.
    """
    keys = [(c, metric, baseline) for c in LEVELS for metric in ("selective_risk", "fpr_accepted")
            for baseline in ("random", "confidence")]
    require(set(matrices) == set(SEEDS), "Incomplete seeds")
    # axes are group, model, level, endpoint, method, and count type
    totals = np.stack([matrices[s] for s in SEEDS], axis=1)
    shape = totals.shape
    g = shape[0]
    require(shape[1:] == (3, 3, 2, 3, 2) and g >= 2, "Pairing dimensions")
    flat = totals.reshape(g, -1)

    def effects(values):
        counts = values.reshape((-1,) + shape[1:])
        require((counts[..., 1] > 0).all(), "Missing denominator in bootstrap")
        ratios = (counts[..., 0] / counts[..., 1]).mean(axis=1)
        return (ratios[..., 0:1] - ratios[..., [2, 1]]).reshape(-1, len(keys))

    point = effects(flat.sum(axis=0))[0]
    rng = np.random.default_rng(314159 + int(experiment[1:]))
    samples = np.empty((draws, len(keys)))
    for i in range(0, draws, 32):
        batch = min(32, draws-i)
        weights = np.stack([np.bincount(rng.integers(g, size=g), minlength=g)
                            for _ in range(batch)]).astype(float)
        samples[i:i+batch] = effects(weights @ flat)
    lower, upper = np.quantile(samples, [ALPHA / 2, 1-ALPHA / 2], axis=0)
    tails = (1 + (np.abs(samples - point) >= np.abs(point)).sum(axis=0)) / (draws + 1)
    return [dict(experiment=experiment, target_coverage=c/100, metric=metric, baseline=baseline,
                 qacs_minus_baseline=point[j], ci95_low=lower[j], ci95_high=upper[j],
                 p_raw=tails[j], groups=g, draws=draws, paired_models=len(SEEDS),
                 analysis="exploratory_fixed_coverage", independent_cohorts=0,
                 h3_status="independent evaluation pending")
            for j, (c, metric, baseline) in enumerate(keys)]

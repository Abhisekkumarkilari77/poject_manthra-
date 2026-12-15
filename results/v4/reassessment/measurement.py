"""Ranking and outcome denominators shared by H2 and H3."""
import hashlib
import numpy as np
from common import require


def split(d, prefix):
    return {k[len(prefix) + 1 :]: v for k, v in d.items() if k.startswith(prefix + "_")}


def eligible(d):
    return ~d["hard_invalid"] & np.isfinite(features(d)).all(axis=1)


def features(d):
    return np.column_stack([d[k] for k in "UDV"])


def combine(d, w):
    return sum(float(v) * d[k] for k, v in zip("UDV", w))


def tie_keys(ids, cohort, seed, salt):
    # A permutation of uint64 IDs using a salt derived without any labels.
    key = hashlib.sha256(f"{cohort}/{seed}/{salt}".encode()).digest()
    x = np.asarray(ids, dtype=np.uint64) ^ np.uint64(int.from_bytes(key[:8], "little"))
    x = (x ^ (x >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27)) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> 31)


def rank(scores, ok, ties):
    pool = np.flatnonzero(ok & np.isfinite(scores))
    if ties is None:
        return pool[np.argsort(scores[pool], kind="stable")]
    return pool[np.lexsort((ties[pool], scores[pool]))]


def prefix(order, n, level):
    k = n * level // 100
    if k < 1 or len(order) < k:
        return None
    out = np.zeros(n, bool)
    out[order[:k]] = True
    return out


def metrics(y, pred, mask):
    if mask is None:
        return dict(
            reason="insufficient_eligible",
            coverage=np.nan,
            selective_risk=np.nan,
            fpr_accepted=np.nan,
            accepted_attack_recall=np.nan,
        )
    y = np.asarray(y, bool)
    pred = np.asarray(pred, bool)
    require(mask.dtype == bool and mask.shape == y.shape == pred.shape, "Mask identity")
    n = len(y)
    a = int(mask.sum())
    positives = int(y.sum())
    tp = int((mask & y & pred).sum())
    fp = int((mask & ~y & pred).sum())
    fn = int((mask & y & ~pred).sum())
    benign = a - tp - fn
    reviewed = int((~mask & y).sum())
    require(tp + fn + reviewed == positives, "Attack accounting")
    reasons = set()

    def ratio(num, den, reason):
        if den == 0:
            reasons.add(reason)
            return np.nan
        return num / den

    return dict(
        n_total=n,
        n_accepted=a,
        n_inspect=n - a,
        coverage=a / n,
        selective_risk=ratio(fp + fn, a, "zero_accepted"),
        fpr_accepted=ratio(fp, benign, "zero_accepted_benign"),
        accepted_attack_recall=ratio(tp, tp + fn, "zero_accepted_attacks"),
        overall_auto_attack_recall=ratio(tp, positives, "zero_attacks"),
        overall_auto_fpr=ratio(fp, n - positives, "zero_benign"),
        attack_escape_rate=ratio(fn, positives, "zero_attacks"),
        attack_inspection_rate=ratio(reviewed, positives, "zero_attacks"),
        tp_accepted=tp,
        fp_accepted=fp,
        fn_accepted=fn,
        inspected_attacks=reviewed,
        detected_then_referred=int((~mask & y & pred).sum()),
        total_attacks=positives,
        total_benign=n - positives,
        accepted_benign=benign,
        accepted_attacks=tp + fn,
        reason="|".join(sorted(reasons)) or "defined",
    )

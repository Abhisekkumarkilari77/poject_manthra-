"""Data access and measurements for the final G5, G9 and G11 study. Holdout labels are masked until a lock exists."""
from __future__ import annotations

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from src.utils.label_vault import SealedLabels
from src.xids import data
from src.xids.explain import shapley
from src.xids.features import features, perturb, valid_change

CFG = yaml.safe_load((data.ROOT / "configs/xids_final.yaml").read_text(encoding="utf-8"))
OUT = data.OUT / "final"
LOCK = OUT / "lock.json"
MASK = -1
_cache: dict = {}


def groups(name):
    if name not in _cache:
        _cache[name] = pd.read_parquet(data.POOL / f"{name}.parquet", columns=["group"]).group.to_numpy(np.uint64)
    return _cache[name]


def is_holdout(name):
    c = CFG["holdout"]
    return pd.util.hash_array(groups(name) ^ np.uint64(c["salt"])) % 10 < c["tenths"]


def rows(name, seed):
    """Train, validation and dev rows from the open groups; final rows from the held-out groups."""
    held, out, start = is_holdout(name), {}, 0
    bucket = pd.util.hash_array(groups(name) ^ np.uint64(seed * 1000003 + 17)) % 10
    for i, (part, tenths) in enumerate(CFG["split"].items()):
        pool = np.flatnonzero(~held & (bucket >= start) & (bucket < start + tenths))
        start += tenths
        out[part] = np.sort(np.random.default_rng([seed, i, 5]).choice(pool, CFG["rows"][part], replace=False))
    out["final"] = np.sort(np.random.default_rng([seed, 9, 5]).choice(np.flatnonzero(held), CFG["rows"]["final"], replace=False))
    return out


def dev_labels(name):
    y = np.load(data.POOL / f"{name}_y.npy").astype(int)
    y[is_holdout(name)] = MASK
    return y


def final_labels(name):
    """Refuses unless the lock exists and no locked model, configuration or threshold has changed."""
    return SealedLabels(data.POOL / f"{name}_y.npy", name=name).open(LOCK).astype(int)


def attack(p, score, threshold, strength, budgets, seed):
    """Same search as run_xids_analysis.attack: score-guided and decision-only, equal query budgets."""
    rng, n = np.random.default_rng(seed), len(p)
    best, best_score = p.copy(), score(features(p))
    flipped, out = np.zeros(n, bool), {}
    for query in range(1, max(budgets) + 1):
        candidate = perturb(p if query <= max(budgets) // 4 or query % 2 else best, strength if query <= 50 else strength ** 0.3, rng)
        allowed = valid_change(p, candidate, strength)
        candidate[~allowed] = p[~allowed]
        s = score(features(candidate))
        better = s < best_score
        best[better], best_score[better] = candidate[better], s[better]
        random_change = perturb(p, strength, rng)
        assert valid_change(p, random_change, strength).all() and valid_change(p, best, strength).all()
        flipped |= score(features(random_change)) < threshold
        if query in budgets:
            out["score", query], out["decision", query] = best_score < threshold, flipped.copy()
    return out


def attack_flows(name, pool, y, seed):
    pick = np.random.default_rng(seed).choice(pool[y[pool] == 1], CFG["g9"]["attack"]["flows"], replace=False)
    return data.flows(name)[np.sort(pick)]


def robust_recall(d, p, seed, strength=None, budgets=None):
    a = CFG["g9"]["attack"]
    found = d.probability(features(p)) >= d.threshold
    result = attack(p, d.probability, d.threshold, strength or a["strength"], budgets or a["budgets"], seed)
    return float(found.mean()), {k: float((found & ~v).mean()) for k, v in result.items()}


def error_signals(d, committee, background, novelty, x, seed):
    """Per-decision explanation signals and ordinary uncertainty signals. No label is used."""
    phi, base = shapley(d.margin, x, background, CFG["g5"]["permutations"], seed)
    size = np.abs(phi)
    strength = size.sum(1)
    share = size / np.maximum(strength[:, None], 1e-12)
    p, t = d.probability(x), d.threshold
    q = np.clip(p, 1e-12, 1 - 1e-12)
    side = np.where(p >= t, max(1 - t, 1e-9), max(t, 1e-9))
    return pd.DataFrame(dict(
        strength=strength, conflict=1 - np.abs(phi.sum(1)) / np.maximum(strength, 1e-12), attribution_entropy=-(share * np.log(share + 1e-12)).sum(1),
        confidence=np.maximum(p, 1 - p), entropy=-(q * np.log(q) + (1 - q) * np.log(1 - q)), margin=np.abs(p - t) / side,
        novelty=novelty(x), disagreement=np.mean([np.abs(c.probability(x) - p) for c in committee], axis=0)))


def auroc(wrong, s):
    return float(roc_auc_score(wrong, s)) if 0 < wrong.sum() < len(wrong) else np.nan

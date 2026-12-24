"""Exploratory downstream diagnostics on frozen operating points."""
from time import perf_counter
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from src.defense.risk_fusion import aurc
from src.evaluation.ablation import ABLATIONS, collapse_diagnostics
from src.explainability.reliability import (
    numerical_additivity,
    explanation_reliability_by_correctness,
)
from .models import fusion_models, fuse


def prefixes(y, risk):
    order = np.argsort(risk, kind="stable")
    r = risk[order]
    n = (
        np.r_[0, np.flatnonzero(r[:-1] != r[1:]) + 1, len(order)]
        if len(order)
        else np.array([0])
    )
    tp = np.r_[0, np.cumsum(y[order])][n]
    thresholds = np.r_[-np.inf, r[n[1:] - 1]]
    return n, tp, thresholds


def policy(y, h, risk, coverage, cap):
    """Exact search in O(n log n). Extra accepted attacks after the last
    true positive can only add false positives, so take the first sufficient
    attack prefix for each predicted-benign prefix."""
    h = h.astype(bool)
    a, tp, ta = prefixes(y[h], risk[h])
    b, fn, tb = prefixes(y[~h], risk[~h])
    j = np.maximum(
        np.searchsorted(a, int(np.ceil(coverage * len(y))) - b),
        np.searchsorted(tp, tp[-1]),
    )
    i = np.flatnonzero(j < len(a))
    k = j[i]
    fp = a[k] - tp[k]
    denom = fp + b[i] - fn[i]
    valid = (denom > 0) & (fp <= cap * denom)
    if not valid.any():
        return None
    i, k = i[valid], k[valid]
    error = (a[k] - tp[k] + fn[i]) / (a[k] + b[i])
    best = np.lexsort((-(a[k] + b[i]), error))[0]
    return tb[i[best]], ta[k[best]]


def crossfit_score(z, y, g, name, seed):
    if name.startswith(("SH01", "SH02", "SH03", "SH04")):
        alpha = {"SH01": 1.0, "SH02": 0.0, "SH03": 0.5}.get(name)
        if alpha is None:
            alpha = int(name.split("_")[1]) / 10
        return fuse(z, name, alpha)
    result = np.empty(len(y))
    for tr, te in GroupKFold(min(3, len(np.unique(g)))).split(z, y, g):
        m = fusion_models(z[tr], y[tr], g[tr], seed)
        if name not in m:
            return None
        result[te] = fuse(z[te], name, m[name])
    return result


def fit_risk(oof, risk_oof, y, g, name, seed, threshold, val_risk, val_h, yv):
    score = crossfit_score(oof, y, g, name, seed)
    if score is None:
        return None
    error = (score >= threshold) != y
    if len(np.unique(error)) < 2:
        return None
    models = {}
    for key, mask in ABLATIONS.items():
        idx = np.flatnonzero(mask)
        if len(idx) > 1 and key != "A8_equal_weight":
            models[key] = (idx, LogisticRegression().fit(risk_oof[:, idx], error))
        else:
            models[key] = (idx, None)
    models["four_signal"] = (np.arange(4), LogisticRegression().fit(risk_oof, error))
    models["monotone"] = (
        np.arange(3),
        HistGradientBoostingClassifier(
            monotonic_cst=[1] * 3, random_state=seed, max_iter=40, early_stopping=False
        ).fit(risk_oof[:, :3], error),
    )
    rules = {}
    for method in ("A1_U_only", "A7_U_D_V"):
        v = risk_score(val_risk, models[method])
        for coverage, cap in ((0.8, 0.1), (0.95, 0.15)):
            rules[method, coverage, cap] = policy(yv, val_h, v, coverage, cap)
    return models, rules


def risk_score(x, m):
    idx, clf = m
    return x[:, idx].mean(1) if clf is None else clf.predict_proba(x[:, idx])[:, 1]


def downstream(risk, y, h, fit, save, record):
    models, rules = fit
    scores = {k: risk_score(risk, m) for k, m in models.items()}
    correct = h == y
    oracle = aurc(correct, (~correct).astype(float))
    for key, r in scores.items():
        loss = aurc(correct, r)
        record(
            "GAP2_RISK_FUSION",
            dict(
                method=key,
                aurc=loss,
                excess_aurc=loss - oracle,
                error_auc=roc_auc_score(~correct, r)
                if len(np.unique(correct)) > 1
                else np.nan,
                **collapse_diagnostics(r),
            ),
        )
    for (key, cov, cap), t in rules.items():
        row = dict(
            method=key,
            target_coverage=cov,
            cap_selective=cap,
            source_feasible=t is not None,
        )
        if t is not None:
            mask = scores[key] <= np.where(h, t[1], t[0])
            save[f"{key}_{cov}"] = mask
            accepted_benign = mask & (y == 0)
            recall = (mask & h)[y == 1].mean()
            row.update(
                coverage=mask.mean(),
                accepted_fpr=h[accepted_benign].mean()
                if accepted_benign.any()
                else np.nan,
                automatic_recall=recall,
                recall_loss=h[y == 1].mean() - recall,
                benign_threshold=t[0],
                attack_threshold=t[1],
            )
        record("GAP3_SELECTIVE_PREDICTION", row)


def noise(model, x, y, h, kind, threshold, seed, record):
    from src.attacks.attack_evaluation import paired_robustness_metrics

    rng = np.random.default_rng(seed)
    i = rng.permutation(np.flatnonzero(x[:, 0] > 0))[:500]
    noisy = x[i].copy()
    noisy[:, 0] *= rng.normal(1, 0.05, len(i))
    if len(i) < 200 or (noisy[:, 0] < 0).any() or len(np.unique(y[i])) < 2:
        record(
            "GAP4_ROBUSTNESS",
            dict(status="insufficient valid pairs", matched_pairs=len(i)),
        )
        return
    after = model.score(model.predict(noisy)[0], kind) >= threshold
    metrics = paired_robustness_metrics(h[i], after, y[i], bootstrap_iterations=10000)
    record(
        "GAP4_ROBUSTNESS",
        dict(
            status="duration excluded by design",
            matched_pairs=len(i),
            queries=len(i),
            **metrics,
        ),
    )


def shapley(model, raw, kind, target=True):
    """Exact interventional Shapley values over four input columns.
    Duration is unused. Evaluate the eight distinct coalitions in one batch."""
    cols = np.arange(1, 4)
    masks = ((np.arange(8)[:, None] >> np.arange(3)) & 1).astype(bool)
    bg = model.background[:4]
    inputs = np.where(
        masks[:, None, None, :], raw[None, :, None, 1:], bg[None, None, :, 1:]
    )
    flat = inputs.reshape(-1, 3)
    unique, inv = np.unique(flat, axis=0, return_inverse=True)
    z = model.predict(np.column_stack((np.zeros(len(unique)), unique)), target)[0]
    result = np.column_stack((z[:, 0], z[:, 2], model.score(z, kind)))[inv.ravel()]
    values = result.reshape(8, len(raw), len(bg), 3).mean(axis=2)
    phi = np.zeros((len(raw), 4, 3))
    for j in cols:
        bit = 1 << (j - 1)
        for k in range(8):
            if not k & bit:
                phi[:, j] += (values[k + bit] - values[k]) * (
                    1 / 6 if k.bit_count() == 1 else 1 / 3
                )
    return values[0], values[-1], phi


def explain(model, x, y, kind, threshold, seed, save, record):
    ids = np.random.default_rng(seed).permutation(len(y))[:500]
    start = perf_counter()
    base, output, phi = shapley(model, x[ids], kind)
    elapsed = perf_counter() - start
    correct = (output[:, 2] >= threshold) == y[ids]
    for j, component in enumerate(("supervised", "benign_ecdf", "final_probability")):
        record(
            "GAP5_SHAP_RELIABILITY",
            dict(
                condition="cross_benchmark",
                component=component,
                rows=len(ids),
                correct=correct.sum(),
                incorrect=(~correct).sum(),
                **numerical_additivity(output[:, j], base[:, j], phi[:, :, j]),
                **explanation_reliability_by_correctness(
                    correct, abs(phi[:, :, j]).max(1)
                ),
            ),
        )
    for cov in (0.8, 0.95):
        key = f"A7_U_D_V_{cov}"
        if key not in save:
            continue
        inspect = ~save[key][ids]
        start = perf_counter()
        if inspect.any():
            check = shapley(model, x[ids[inspect]], kind)[2]
            difference = abs(check - phi[inspect]).max()
        else:
            difference = np.nan
        triggered = perf_counter() - start
        record(
            "GAP6_XAI_EFFICIENCY",
            dict(
                target_coverage=cov,
                rows=len(ids),
                inspections=inspect.sum(),
                always_seconds=elapsed,
                triggered_seconds=triggered,
                savings=1 - triggered / elapsed,
                max_attribution_difference=difference,
            ),
        )

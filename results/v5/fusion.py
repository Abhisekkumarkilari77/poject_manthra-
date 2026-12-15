"""Fit risk rankings and assess penalties on reserved source groups."""
from .base import (
    OUT,
    T,
    MAN,
    D,
    P,
    LEVELS,
    signals,
    table,
    check,
    sid,
    js,
    save,
    digest,
    rank,
    accept,
    tie_keys,
    rates,
    token,
    sha,
    stamp,
    intact,
    signature,
)
from .calibration import fit_selected, combine
from .models import ordered, scores, eval_dir, check_model
from .classifiers import partitions, folds, threshold, require_classifiers
from src.defense.uncertainty import uncertainty
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.special import expit

PENALTIES = D["referral"]["penalties_for_referring_predicted_attacks"]
METHODS = ("UD", "marginD")


def weight(g):
    _, inv, n = np.unique(g, return_inverse=True, return_counts=True)
    w = 1.0 / n[inv]
    return w / w.mean()


def inputs(s, p, cut):
    return dict(U=uncertainty(p), D=s["D"], V=s["V"], margin=1 - np.abs(p - cut))


def logit(x, y, g):
    check(len(y) > 0, "No eligible source examples")
    w = weight(g)
    if len(np.unique(y)) == 1:
        return dict(constant=float(y[0]))
    sc = StandardScaler().fit(x, sample_weight=w)
    lr = LogisticRegression(
        max_iter=1000, C=P["execution"]["source_cv_regularization_C"]
    ).fit(sc.transform(x), y, sample_weight=w)
    return dict(
        mean=sc.mean_.tolist(),
        scale=sc.scale_.tolist(),
        coef=lr.coef_[0].tolist(),
        bias=lr.intercept_[0],
    )


def apply(model, x):
    if "constant" in model:
        return np.full(len(x), model["constant"])
    return expit(((x - model["mean"]) / model["scale"]) @ model["coef"] + model["bias"])


def matrix(a, method):
    return np.column_stack((a["U" if method == "UD" else "margin"], a["D"])).astype(
        float
    )


def fit(s, p, cut, idx):
    a = inputs(s, p, cut)
    ok = idx[~s["hard_invalid"][idx]]
    error = (p[ok] >= cut) != s["y"][ok]
    return {m: logit(matrix(a, m)[ok], error, s["group"][ok]) for m in METHODS}


def compute(model, s, p):
    a = inputs(s, p, model["threshold"])
    a["A7"] = combine(a["U"], a["D"], a["V"], model["weights"])
    for m in METHODS:
        a[m] = apply(model["logits"][m], matrix(a, m))
    return a


def policies(a, pred, chosen, random):
    result = (
        {**a, "random": random, "confidence": 1 - np.maximum(a["prob"], 1 - a["prob"])}
        if "prob" in a
        else dict(a, random=random)
    )
    result.pop("prob", None)
    for v in PENALTIES:
        result[f"protect{v:g}"] = a[chosen] - v * pred
    return result


def cross_validate(r, s, arm, p, key):
    g = s["group"]
    _, val = partitions(g)
    y = s["y"]
    hard = s["hard_invalid"]
    truth = y[val]
    eligible = ~hard[val]
    pred = np.empty(len(val), bool)
    prob = {m: np.empty(len(val)) for m in METHODS}
    for _, hold in folds(g[val]):
        va = val[hold]
        tr = np.flatnonzero(~np.isin(g, g[va]))
        cut, _ = threshold(arm, r, p[tr], y[tr])
        pred[hold] = p[va] >= cut
        fitted = fit(s, p, cut, tr)
        a = inputs(s, p, cut)
        for m in METHODS:
            prob[m][hold] = apply(fitted[m], matrix(a, m)[va])
    w = weight(g[val][eligible])
    error = pred != truth
    briers = {
        m: np.average((error[eligible] - q[eligible]) ** 2, weights=w)
        for m, q in prob.items()
    }
    chosen = min(briers, key=briers.get)
    tie = tie_keys(val, r.source_digest, r.seed, "selection")
    rows = []
    for m, q in prob.items():
        for v in PENALTIES:
            order = rank(q - v * pred, ~eligible, tie)
            for level in LEVELS:
                mask = accept(order, len(val), level)
                row = dict(
                    **key,
                    method=m,
                    penalty=v,
                    level=level,
                    chosen=m == chosen,
                    group_brier=briers[m],
                    **rates(truth, pred, mask),
                )
                for cls in (0, 1):
                    use = (pred == cls) & eligible
                    row[f"brier_{cls}"] = (
                        np.mean((error[use] - q[use]) ** 2) if use.any() else None
                    )
                    accepted = use & mask if mask is not None else np.zeros_like(use)
                    row[f"accepted_error_{cls}"] = (
                        error[accepted].mean() if accepted.any() else None
                    )
                rows.append(row)
    return chosen, rows


def directory(r, arm):
    return OUT / "runs" / "fusion" / sid(r) / (arm + ".json")


def arm_list(r, selection):
    return list(dict.fromkeys(("R0", selection[sid(r)]["arm"])))


def source_models():
    selection = require_classifiers()
    for cohort in ordered():
        r = cohort[0]
        for arm in arm_list(r, selection):
            yield cohort, arm


def identity():
    return token(
        signature("fusion", "classifiers", "calibration"), sha(MAN / "classifiers.json")
    )


def require_fusion():
    check(intact(MAN / "fusion.json", identity()), "Rerun risk models")


def run():
    cv = []
    files = []
    rules = []
    params = []
    for cohort, arm in source_models():
        r = cohort[0]
        check_model(cohort, arm)
        s = signals(r, "selection", True)
        p = np.asarray(scores(r, arm, "selection"), float)
        cut = js(eval_dir(r, arm) / "decision.json")["threshold"]
        key = dict(source_id=sid(r), arm=arm)
        method, validation = cross_validate(r, s, arm, p, key)
        cv.extend(validation)
        opt = fit_selected(r, s, p, cut)
        model = dict(
            **key,
            threshold=cut,
            weights=opt["weights"],
            chosen=method,
            logits=fit(s, p, cut, np.arange(len(p))),
        )
        ok = ~s["hard_invalid"]
        v = nunique(s["V"][ok])
        rules.append(
            dict(
                **key,
                eligible=ok.sum(),
                mandatory=(~ok).sum(),
                distinct_v=v,
                learned_v=False,
                reason="constant" if v <= 1 else "no independently validated counter",
            )
        )
        a = compute(model, s, p)
        a["prob"] = p
        priorities = policies(
            a,
            p >= cut,
            method,
            tie_keys(np.arange(len(p)), r.source_digest, r.seed, "random")
            / float(2**64),
        )
        model["tau"] = {
            m: {
                str(l): float(q)
                for l, q in zip(LEVELS, np.quantile(x[ok], np.array(LEVELS) / 100))
            }
            for m, x in priorities.items()
        }
        path = directory(r, arm)
        save(path, model)
        files.append(path)
        params.append(
            dict(
                **key,
                chosen=method,
                threshold=cut,
                wu=opt["weights"][0],
                wd=opt["weights"][1],
                wv=opt["weights"][2],
                source_model_hash=sha(path),
            )
        )
    for name, rows in (
        ("source_policy_cv", cv),
        ("rule_applicability", rules),
        ("fusion_parameters", params),
    ):
        table(name, rows)
        files.append(T / (name + ".csv"))
    stamp(MAN / "fusion.json", identity(), files)
    print(
        "Fitted source rankings",
        len(params),
        "held-out policy comparisons",
        len(cv),
        flush=True,
    )


def nunique(x):
    return len(np.unique(x))

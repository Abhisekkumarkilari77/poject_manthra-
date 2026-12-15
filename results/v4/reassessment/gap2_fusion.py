"""Replay the historical ablations, then evaluate all 12 paired H2 contrasts."""
from common import (
    P,
    V3,
    TABLES,
    KEY,
    require,
    complete,
    compare,
    read,
    table,
    cached,
    valid_source,
)
from inference import directional, holm, legacy_contrasts
from measurement import (
    split,
    features,
    combine,
    eligible,
    rank,
    prefix,
    metrics,
    tie_keys,
)
from gap2.run_v3_gap2 import ABLATIONS, aurc_eaurc
from src.utils.leakage import DataSplit
from src.defense.risk_fusion import calibrate_weights_and_tau
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
import numpy as np
import pandas as pd

LEVELS = P["H2"]["levels"]
G2 = V3 / "gap2/tables"
MODES = [
    "source_calibrated_coverage",
    "matched_fixed_coverage",
    "unlabeled_target_quantile",
]


def weights(g):
    _, inv, n = np.unique(g, return_counts=True, return_inverse=True)
    w = 1.0 / n[inv]
    return w / w.mean()


def calibrated(s, role, active=(1, 1, 1)):
    valid_source(role)
    return calibrate_weights_and_tau(
        s["U"],
        s["D"],
        s["V"],
        hard=s["hard_invalid"],
        correct=(s["label"] == s["y"]),
        s_val=DataSplit("selection", role, None, s["y"]),
        active=active,
    )


def fit_lr(s, role, seed, ud=False):
    valid_source(role)
    ok = eligible(s)
    g = s["group"][ok]
    y = (s["label"] != s["y"])[ok].astype(int)
    x = features(s)[ok]
    w = weights(s["group"])[ok]
    if not ud:
        return LogisticRegression(max_iter=1000, random_state=seed).fit(
            x, y, sample_weight=w
        )
    x = x[:, :2]

    def fit(idx, c):
        sc = StandardScaler().fit(x[idx], sample_weight=w[idx])
        model = LogisticRegression(C=c, max_iter=1000, random_state=seed).fit(
            sc.transform(x[idx]), y[idx], sample_weight=w[idx]
        )
        return sc, model

    errors = {}
    for c in (0.1, 1.0, 10.0):
        pred = np.empty(len(x))
        for tr, val in GroupKFold(3).split(x, y, g):
            sc, model = fit(tr, c)
            pred[val] = model.predict_proba(sc.transform(x[val]))[:, 1]
        errors[c] = np.average((pred - y) ** 2, weights=w)
    best = min(errors, key=errors.get)
    return (*fit(np.arange(len(x)), best), best, errors[best])


def replay(r, ab, curves, ties, params, candidates):
    data = cached(r)
    s, t = split(data, "selection"), split(data, "target")
    ok = eligible(t)
    n = len(ok)
    ids = np.arange(n)
    keys = {
        salt: tie_keys(ids, r.feature_digest, r.seed, salt) for salt in P["tie_salts"]
    }
    key = dict(experiment=r.experiment, seed=r.seed, source=r.source, target=r.target)
    methods = {}
    for name, active in ABLATIONS.items():
        fit = calibrated(s, r.source_role, active)
        w = fit["weights"]
        methods[name] = (combine(s, w), combine(t, w))
        params.append(
            dict(
                **key,
                method=name,
                wu=w[0],
                wd=w[1],
                wv=w[2],
                tau=fit["tau"],
                type="simplex"
            )
        )
    lr = fit_lr(s, r.source_role, r.seed)
    # V3 stores logistic probabilities in float64 before interpolating quantiles.
    methods["logistic_group"] = tuple(
        lr.predict_proba(features(d))[:, 1].astype(np.float64) for d in (s, t)
    )
    a, b, c = lr.coef_[0]
    params.append(
        dict(
            **key,
            method="logistic_group",
            wu=a,
            wd=b,
            wv=c,
            intercept=lr.intercept_[0],
            type="logit"
        )
    )
    for name, (ss, tt) in methods.items():
        auc, excess = aurc_eaurc(tt, (t["label"] != t["y"]).astype(float), ok)
        curves.append(dict(**key, ablation=name, aurc=auc, eaurc=excess))
        order = rank(tt, ok, None)
        for lvl in LEVELS:
            cov = lvl / 100.0
            tau_s = float(np.quantile(ss[eligible(s)], cov))
            tau_u = float(np.quantile(tt[ok], cov))
            for mode, mask, tau in zip(
                MODES,
                (ok & (tt <= tau_s), prefix(order, n, lvl), ok & (tt <= tau_u)),
                (tau_s, np.nan, tau_u),
            ):
                m = metrics(t["y"], t["label"], mask)
                ab.append(
                    dict(
                        **key,
                        ablation=name,
                        mode=mode,
                        target_coverage=cov,
                        tau=tau,
                        attack_recall_accepted=m["accepted_attack_recall"],
                        **m
                    )
                )
        if name not in P["H2"]["arms"] + ["A7_U_D_V", "logistic_group"]:
            continue
        for salt, k in keys.items():
            order = rank(tt, ok, k)
            sorted_scores = tt[order]
            for lvl in LEVELS:
                mask = prefix(order, n, lvl)
                count = n * lvl // 100
                cutoff = sorted_scores[count - 1] if mask is not None else np.nan
                boundary = int((sorted_scores == cutoff).sum())
                m = metrics(t["y"], t["label"], mask)
                ties.append(
                    dict(
                        **key,
                        method=name,
                        salt=salt,
                        level=lvl,
                        cutoff=cutoff,
                        boundary_ties=boundary,
                        tie_control=bool(np.ptp(sorted_scores) == 0)
                        if len(order)
                        else False,
                        **m
                    )
                )
    # Optional U+D model. Only the source selection partition enters fitting.
    sc, model, c, cv = fit_lr(s, r.source_role, r.seed, True)
    scores = model.predict_proba(sc.transform(features(t)[:, :2]))[:, 1]
    for method, values in [
        ("UD_standardized", scores),
        ("logistic_group", methods["logistic_group"][1]),
    ]:
        order = rank(values, ok, keys["primary"])
        for lvl in LEVELS:
            m = metrics(t["y"], t["label"], prefix(order, n, lvl))
            candidates.append(
                dict(
                    **key,
                    method=method,
                    level=lvl,
                    source_cv_brier=cv if method == "UD_standardized" else np.nan,
                    C=c if method == "UD_standardized" else 1.0,
                    **m
                )
            )
        for prediction in [0, 1]:
            use = ok & (t["label"] == prediction)
            err = (t["label"][use] != t["y"][use]).astype(float)
            if len(err):
                candidates.append(
                    dict(
                        **key,
                        method=method,
                        prediction=prediction,
                        eligible=len(err),
                        predicted_error=values[use].mean(),
                        observed_error=err.mean(),
                        brier=np.mean((err - values[use]) ** 2)
                    )
                )


def secondary(ab, curves):
    rows = []
    for mode in MODES + ["full_curve_aurc"]:
        full = mode == "full_curve_aurc"
        sub = curves if full else ab[(ab["mode"] == mode) & (ab.target_coverage == 0.8)]
        for cand in ("A7_U_D_V", "logistic_group"):
            for base in P["H2"]["arms"][:2]:
                for level, n, e, p in legacy_contrasts(
                    sub,
                    "ablation",
                    "aurc" if full else "selective_risk",
                    base,
                    cand,
                    "greater",
                    not full,
                ):
                    rows.append(
                        dict(
                            level=level,
                            mode=mode,
                            candidate=cand,
                            baseline=base,
                            n=n,
                            mean_risk_reduction=e,
                            p_raw=p,
                        )
                    )
    out = holm(pd.DataFrame(rows), 28)
    compare(
        out,
        G2 / "h2_statistical_results.csv",
        ["level", "mode", "candidate", "baseline"],
    )
    table("h2_secondary", out)


def primary(ties):
    out = []
    for salt in P["tie_salts"]:
        tests = []
        for lvl in LEVELS:
            z = ties[(ties.salt == salt) & (ties.level == lvl)]
            err = z.pivot(index=KEY, columns="method", values="selective_risk")
            for base in P["H2"]["arms"]:
                pairs = (err[base] - err.A7_U_D_V).rename("effect").reset_index()
                base_rows = z[z.method == base]
                tests.append(
                    dict(
                        salt=salt,
                        level=lvl,
                        baseline=base,
                        candidate="A7_U_D_V",
                        baseline_error=err[base].mean(),
                        combined_error=err.A7_U_D_V.mean(),
                        baseline_constant_runs=base_rows.tie_control.sum(),
                        mean_boundary_ties=base_rows.boundary_ties.mean(),
                        **directional(pairs, "H2")
                    )
                )
        out.append(holm(pd.DataFrame(tests), P["H2"]["family"]))
    table("h2_primary_12", out[0])
    table("h2_tie_contrasts", pd.concat(out))


def run():
    ab = []
    curves = []
    ties = []
    params = []
    candidates = []
    for r in complete(read("run_inventory")).itertuples():
        replay(r, ab, curves, ties, params, candidates)
        print(r.experiment, r.seed, "fusion replay", flush=True)
    ab = table("ablation_replay", ab)
    curves = table("aurc_replay", curves)
    ties = table("tie_sensitivity", ties)
    table("fusion_weights", params)
    candidate = pd.DataFrame(candidates)
    table("ud_candidate", candidate[candidate.level.notna()].dropna(axis=1, how="all"))
    table(
        "class_calibration", candidate[candidate.level.isna()].dropna(axis=1, how="all")
    )
    require(len(ab) == 1728, "Ablation grid")
    compare(
        ab,
        G2 / "ablation_6dir.csv",
        KEY + ["ablation", "mode", "target_coverage"],
        ["coverage", "selective_risk", "attack_recall_accepted", "fpr_accepted"],
    )
    compare(curves, G2 / "aurc_6dir.csv", KEY + ["ablation"], ["aurc", "eaurc"])
    secondary(ab, curves)
    primary(ties)
    from plots import fusion

    fusion(ties[ties.salt == "primary"])

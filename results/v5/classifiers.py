"""Select operating points on grouped source folds. Score locked classifiers separately."""
from .base import (
    D,
    ALL,
    MAN,
    OUT,
    T,
    KEY,
    arrays,
    table,
    save,
    sha,
    signature,
    token,
    check,
    signals,
    target_y,
    sid,
    uid,
    read,
    unique,
    rates,
    digest,
    stamp,
    intact,
    js,
)
from .models import ordered, scores, check_model, folder, eval_dir
from .inventory import split_file
from .calibration import require_parity
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score, roc_auc_score

CAP = D["source_fpr_cap"]
FOLDS = D["source_selection_folds"]


def folds(g):
    return GroupKFold(FOLDS).split(g, groups=g)


def partitions(g):
    # The policy assessment groups never participate in classifier choice.
    # A single repeated flow can fill the first fold in UNSW. Reserve
    # the fold containing the greatest number of distinct groups.
    dev, policy = max(folds(g), key=lambda x: len(np.unique(g[x[1]])))
    check(min(len(np.unique(g[k])) for k in (dev, policy)) >= FOLDS, "Too few groups")
    return dev, policy


def curve(p, y):
    p = np.asarray(p, dtype=float)
    check(
        p.ndim == 1
        and p.shape == y.shape
        and len(y)
        and np.isfinite(p).all()
        and p.min() >= 0
        and p.max() <= 1
        and np.isin(y, [0, 1]).all(),
        "Invalid source scores",
    )
    order = np.argsort(-p, kind="stable")
    q = p[order]
    end = np.flatnonzero(np.r_[q[1:] != q[:-1], True])
    tp = np.cumsum(y[order], dtype=np.int64)[end]
    fp = end + 1 - tp
    pos = tp[-1]
    neg = len(y) - pos
    fn = pos - tp
    tn = neg - fp
    return dict(
        cutoff=q[end],
        tp=tp,
        fp=fp,
        recall=tp / max(pos, 1),
        fpr=fp / max(neg, 1),
        precision=tp / (end + 1),
        macro=tp / (2 * tp + fp + fn) + tn / np.maximum(1, 2 * tn + fp + fn),
    )


def choose(p, y, cap=CAP):
    c = curve(p, y)
    fallback = (np.nextafter(1.0, 2.0), "all_negative")
    if len(np.unique(y)) < 2:
        return fallback[0], "missing_class"
    ok = (c["fpr"] <= cap) & (c["tp"] > 0)
    if not ok.any():
        return fallback
    idx = np.flatnonzero(ok)
    i = idx[
        np.lexsort(
            tuple(
                c[k][ok] * v
                for k, v in (("cutoff", -1), ("macro", -1), ("fpr", 1), ("recall", -1))
            )
        )[0]
    ]
    return float(c["cutoff"][i]), "feasible"


def threshold(arm, r, p, y):
    return (float(r.threshold), "historical") if arm == "R0" else choose(p, y)


def counts(pred, y):
    a = rates(y, pred, np.ones(len(y), bool))
    tp, fp, fn = a["tp_accepted"], a["fp_accepted"], a["fn_accepted"]
    tn = len(y) - tp - fp - fn

    def ratio(a, b):
        return a / b if b else np.nan

    return dict(
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        recall=a["overall_auto_attack_recall"],
        fpr=a["overall_auto_fpr"],
        accuracy=(tp + tn) / len(y),
        attack_precision=ratio(tp, tp + fp),
        benign_precision=ratio(tn, tn + fn),
        benign_recall=ratio(tn, tn + fp),
        macro_f1=tp / max(2 * tp + fp + fn, 1) + tn / max(2 * tn + fp + fn, 1),
        reason=a["reason"],
    )


def evaluate(y, p, cut):
    both = len(np.unique(y)) == 2
    return dict(
        **counts(p >= cut, y),
        pr_auc_ap=average_precision_score(y, p) if both else np.nan,
        roc_auc=roc_auc_score(y, p) if both else np.nan,
        brier=np.mean((p - y) ** 2),
        unique_scores=len(np.unique(p)),
    )


def select(cohort, arms, hist):
    r = cohort[0]
    s = signals(r, "selection", True)
    y = s["y"]
    g = s["group"]
    dev, policy = partitions(g)
    cv = list(folds(g[dev]))
    rows = []
    curves = {}
    for arm in arms:
        check_model(cohort, arm)
        p = scores(r, arm, "selection").astype(float)
        pred = np.zeros(len(dev), bool)
        fail = 0
        for tr, va in cv:
            t, status = threshold(arm, r, p[dev[tr]], y[dev[tr]])
            pred[va] = p[dev[va]] >= t
            fail += status not in ("feasible", "historical")
        res = counts(pred, y[dev])
        t, status = threshold(arm, r, p, y)
        full = counts(p >= t, y)
        if arm == "R1":
            check(
                full["tp"] == hist.loc[(r.source_digest, r.seed)].best_source_tp_at_cap,
                "Frozen threshold audit",
            )
        curves.update({arm + "_" + k: v for k, v in curve(p, y).items()})
        for cls in (0, 1):
            curves[f"{arm}_hist_{cls}"] = np.histogram(
                p[y == cls], bins=50, range=(0, 1)
            )[0]
        eligible = (
            not fail and res["fpr"] <= CAP and status == "feasible" and res["tp"] > 0
        )
        rows.append(
            dict(
                source_id=sid(r),
                seed=r.seed,
                arm=arm,
                threshold=t,
                status=status,
                eligible=eligible,
                source=r.source,
                development=len(dev),
                policy=len(policy),
                failed_folds=fail,
                selection_tp=full["tp"],
                selection_fpr=full["fpr"],
                selection_recall=full["recall"],
                source_probabilities=digest(p),
                **{"cv_" + k: v for k, v in res.items()},
            )
        )
    options = [a for a in rows if a["eligible"]]
    winner = (
        min(
            options,
            key=lambda a: (-a["cv_recall"], a["cv_fpr"], -a["cv_macro_f1"], a["arm"]),
        )["arm"]
        if options
        else "R0"
    )
    for a in rows:
        a["selected"] = a["arm"] == winner
    arrays(OUT / "runs" / "curves" / (sid(r) + ".npz"), **curves)
    return rows, dict(
        arm=winner,
        reason="source_cv" if options else "no_feasible_candidate_reference_only",
        classifier_groups=digest(g[dev]),
        policy_groups=digest(g[policy]),
    )


def identity(arms):
    return token(
        signature("classifiers", "models", "calibration", "features", "inventory"),
        arms,
        sha(MAN / "inputs.json"),
        [sha(folder(c[0], arm) / "complete.json") for c in ordered() for arm in arms],
    )


def require_classifiers():
    require_parity()
    check(
        intact(MAN / "classifiers.json", identity(ALL)),
        "Complete the five-arm classifier grid",
    )
    return js(MAN / "selection_log.json")


def run(arms):
    require_parity()
    arms = [a for a in ALL if a in arms]
    check("R0" in arms, "R0 required")
    hist = unique(
        read("source_threshold_audit", OUT / "planning"), ["source_digest", "seed"]
    )
    selected = {}
    thresholds = []
    files = []
    groups = ordered()
    for cohort in groups:
        rows, pick = select(cohort, arms, hist)
        selected[sid(cohort[0])] = pick
        thresholds.extend(rows)
        files.append(OUT / "runs" / "curves" / (sid(cohort[0]) + ".npz"))
    df = table("source_thresholds", thresholds)
    save(MAN / "selection_log.json", selected)
    records = []
    cal = []
    holds = []
    for cohort in groups:
        r = cohort[0]
        with np.load(split_file(r)) as z:
            vy = z["y"][z["final_validation"]]
        for a in df[df.source_id == sid(r)].itertuples():
            arm = a.arm
            t = a.threshold
            val = evaluate(vy, scores(r, arm, "final_validation").astype(float), t)
            holds.append(dict(source_id=sid(r), arm=arm, **val))
            for v in cohort:
                key = dict(experiment=v.experiment, seed=v.seed, arm=arm)
                p = np.asarray(scores(v, arm, "target"), float)
                pred = p >= t
                path = eval_dir(v, arm) / "decision.json"
                info = dict(
                    probabilities=digest(p),
                    prediction=digest(pred),
                    threshold=t,
                    cohort=v.feature_digest,
                    source_id=sid(v),
                    n=len(p),
                )
                save(path, info)
                files.append(path)
                y = target_y(v)
                m = evaluate(y, p, t)
                if arm == "R0":
                    np.testing.assert_allclose(
                        [val["macro_f1"], m["macro_f1"]],
                        [v.within, v.cross],
                        atol=1e-10,
                        rtol=0,
                    )
                records.append(
                    dict(
                        **key,
                        **info,
                        selected=a.selected,
                        status=a.status,
                        source_f1=val["macro_f1"],
                        transfer_delta=m["macro_f1"] - val["macro_f1"],
                        **m,
                    )
                )
                for cls in (0, 1):
                    ix = pred == cls
                    cal.append(
                        dict(
                            **key,
                            predicted_class=cls,
                            n=ix.sum(),
                            mean_p=p[ix].mean() if ix.any() else None,
                            prevalence=y[ix].mean() if ix.any() else None,
                            brier=np.mean((p[ix] - y[ix]) ** 2) if ix.any() else None,
                        )
                    )
    table("source_validation", holds)
    table("class_calibration", cal)
    df = table("classifier_comparison", records)
    check(len(unique(df, KEY + ["arm"])) == 18 * len(arms), "Classifier grid size")
    base = unique(df[df.arm == "R0"], KEY)
    delta = []
    for a in df.itertuples():
        b = base.loc[(a.experiment, a.seed)]
        if a.arm == "R1":
            check(a.probabilities == b.probabilities, "Threshold changed probabilities")
        delta.append(
            dict(
                experiment=a.experiment,
                seed=a.seed,
                arm=a.arm,
                selected=a.selected,
                **{
                    k + "_pp": 100 * (getattr(a, k) - b[k])
                    for k in ("recall", "fpr", "macro_f1")
                },
            )
        )
    table("classifier_deltas", delta)
    tab = table(
        "classifier_by_direction",
        df.groupby(["arm", "experiment"], as_index=False)[
            ["recall", "fpr", "macro_f1", "pr_auc_ap", "brier"]
        ].mean(),
    )
    table("worst_direction", tab.loc[tab.groupby("arm").recall.idxmin()])
    print(tab.groupby("arm").mean(numeric_only=True).round(5), flush=True)
    files += [MAN / "selection_log.json"] + [
        T / (n + ".csv")
        for n in (
            "classifier_comparison",
            "source_thresholds",
            "source_validation",
            "class_calibration",
            "classifier_deltas",
            "classifier_by_direction",
            "worst_direction",
        )
    ]
    stamp(MAN / "classifiers.json", identity(arms), files)

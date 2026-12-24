"""Retrospective audit from saved row predictions, and a source-only ranking trial."""
import json
import hashlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from scripts.v9_integrity import ROOT, OUT, save, digest
from src.evaluation.remaining_gap_gate import (
    load_remaining_gap_config,
    evaluate_gap2,
    evaluate_gap3,
    SUPPORTED_RUNS,
)
from src.proposed.risk import ranks, aurc, RankFusion, predict, evaluate
from src.explainability.conditional_separation import separation_estimate
from src.explainability.normalized_fidelity import compute_deletion_metrics
from src.defense.joint_risk.feasibility_certificate import (
    compute_feasibility_certificate,
)

RES = ROOT / "results"
PROP = RES / "proposed_gaps"


def rank_weights(x, err, seed):
    """Pair logistic loss comparing errors to correct predictions on source only."""
    rng = np.random.default_rng(seed)
    if len(np.unique(err)) < 2:
        raise ValueError("Pairwise fit lacks error support")
    z = ranks(x, x)
    pos = rng.choice(np.flatnonzero(err), size=4096)
    neg = rng.choice(np.flatnonzero(~err), size=4096)
    diff = z[pos] - z[neg]
    fit = LogisticRegression(fit_intercept=False, C=0.1).fit(
        np.vstack([diff, -diff]), np.repeat([1, 0], len(diff))
    )
    return fit.coef_[0]


def nested(x, err, groups, seed):
    """Nested verification of adaptive fallback. Base classifier is already frozen."""

    def split(ids, n):
        for a, b in GroupKFold(n).split(ids, groups=groups[ids]):
            train, test = ids[a], ids[b]
            if np.intersect1d(groups[train], groups[test]).size:
                raise ValueError("OOF group overlap")
            yield train, test

    def select(ids):
        losses = []
        for fit, val in split(ids, 3):
            w = rank_weights(x[fit], err[fit], seed)
            z = ranks(x[fit], x[val])
            losses.append([aurc(err[val], score) for score in [*z.T, z @ w]])
        a = np.array(losses)
        return int(np.argmin(a.mean(0) + a.max(0)))

    ids = np.arange(len(x))
    summary = []
    for fit, val in split(ids, 3):
        choice = select(fit)
        z = ranks(x[fit], x[val])
        w = rank_weights(x[fit], err[fit], seed)
        scores = [*z.T, z @ w]
        summary.append(aurc(err[val], scores[choice]))
    return rank_weights(x, err, seed), select(ids), float(np.mean(summary))


def paired_interval(score, correct, groups, seed):
    """Bootstrap observed target feature groups, keeping each group intact."""
    _, inv = np.unique(groups, return_inverse=True)
    totals = np.array(
        [
            np.bincount(inv, weights=v)
            for v in (score * correct, correct, score * ~correct, ~correct)
        ]
    )
    rng = np.random.default_rng(seed)
    pick = rng.integers(totals.shape[1], size=(1000, totals.shape[1]))
    a, b, c, d = totals[:, pick].sum(2)
    ok = (b > 0) & (d > 0)
    if ok.sum() < 950:
        return np.nan, np.nan
    return np.quantile(a[ok] / b[ok] - c[ok] / d[ok], [0.025, 0.975])


def run():
    cfg = load_remaining_gap_config(ROOT / "configs/remaining_gaps.yaml")
    frozen = json.loads((PROP / "frozen_policies.json").read_text())
    historical = []
    selective = []
    reliab = []
    alternative = []
    oracles = []
    audits = []
    for exp, seed in sorted(SUPPORTED_RUNS):
        tag = f"{exp}_s{seed}"
        info = json.loads((PROP / "replay" / (tag + ".json")).read_text())
        path = PROP / "replay" / (tag + ".npz")
        src = RES / "v4/reassessment/cache" / (tag + ".npz")
        identity = info["identity"]
        if (
            info["signature"][1] != digest(src)
            or info["digest"] != digest(path)
            or identity["experiment"] != exp
            or identity["seed"] != seed
        ):
            raise ValueError("Input provenance mismatch " + tag)
        with np.load(src) as f, np.load(path) as detail, np.load(
            PROP / "decisions" / (tag + ".npz")
        ) as decisions:

            def signals(scope):
                return np.column_stack(
                    (f[scope + "_U"], f[scope + "_D"], detail[scope + "_v"])
                )

            x = signals("selection")
            err = f["selection_label"] != f["selection_y"]
            w, chosen, outer = nested(x, err, f["selection_group"], seed)
            save(
                "ranking_" + tag + ".json",
                dict(
                    weights=w.tolist(),
                    source_choice=chosen,
                    outer_aurc=outer,
                    provenance=info["signature"],
                    methods=["U", "D", "V", "pairwise"],
                ),
            )
            entry = frozen[tag]
            baseline = RankFusion(x, np.array(entry["weights"]))
            pred = f["target_label"]
            test = signals("target")
            scores, masks = predict(baseline, entry["policies"], test, pred)
            np.testing.assert_allclose(
                scores["A7_U_D_V"], decisions["risk"], rtol=0, atol=1e-12
            )
            for meta, mask in masks:
                np.testing.assert_array_equal(
                    mask, decisions[meta["method"] + "_" + str(meta["target_coverage"])]
                )
            pair = ranks(x, test) @ w
            y = f["target_y"]
            r, p, _ = evaluate(scores, masks, pred, y, identity)
            historical.extend(r)
            selective.extend(p)
            alternative.extend(
                [
                    dict(
                        row,
                        aurc=float(aurc(pred != y, pair)),
                        collapse=bool(np.std(pair) < 1e-8),
                    )
                    if row["method"] == "A7_U_D_V"
                    else row
                    for row in r
                ]
            )
            for cov, cap in zip(
                cfg["gap3"]["coverages"], cfg["gap3"]["accepted_fpr_limits"]
            ):
                cert = compute_feasibility_certificate(y, pred, cov, cap)
                oracles.append(dict(experiment=exp, seed=seed, **cert))
            ids = detail["ids"]
            if len(ids) != 500 or len(np.unique(ids)) != 500:
                raise ValueError("Duplicate or incomplete explanation cohort")
            np.testing.assert_array_equal(y[ids], detail["labels"])
            np.testing.assert_array_equal(pred[ids], detail["prediction"])
            correct = pred[ids] == y[ids]
            deletion = compute_deletion_metrics(
                detail["probability"], detail["masked"][0], pred[ids]
            )
            signed = deletion["fidelity_signed"]
            sep = separation_estimate(signed, correct)
            np.testing.assert_allclose(
                info["shap"]["mean_separation"], sep["separation"], atol=1e-10
            )
            lo, hi = paired_interval(signed, correct, f["target_group"][ids], seed)
            reliab.append(
                dict(
                    experiment=exp,
                    seed=seed,
                    unique_ids=len(ids),
                    signed=sep["separation"],
                    lo=lo,
                    hi=hi,
                    incorrect=int((~correct).sum()),
                    normalized=separation_estimate(deletion["fidelity_norm"], correct)[
                        "separation"
                    ],
                    implied_base_std=float(
                        np.std(detail["raw"] - detail["phi"].sum(1))
                    ),
                )
            )
            audits.append(
                dict(
                    experiment=exp,
                    seed=seed,
                    source_hash=identity.get("source_cohort_sha256"),
                    target_hash=identity.get("target_cohort_sha256"),
                    model=identity["model_hash"],
                    target_group_sequence_sha256=hashlib.sha256(
                        f["target_group"].tobytes()
                    ).hexdigest(),
                    n_target=len(y),
                    n_source=len(x),
                    source_choice=["U", "D", "V", "pairwise"][chosen],
                    selection_target_group_intersection=len(
                        np.intersect1d(f["selection_group"], f["target_group"])
                    ),
                    source_nested_aurc=outer,
                    weights=w.tolist(),
                    fallback_target_aurc=float(
                        aurc(pred != y, pair if chosen == 3 else test[:, chosen])
                    ),
                )
            )
    risk = pd.DataFrame(historical)
    policy = pd.DataFrame(selective)
    alt = pd.DataFrame(alternative)
    for name, data in [
        ("risk_replay", risk),
        ("selection_replay", policy),
        ("ranking_trial", alt),
        ("shap_replay", reliab),
        ("row_audit", audits),
    ]:
        pd.DataFrame(data).to_csv(OUT / (name + ".csv"), index=False)
    save("row_oracles.json", oracles)
    for actual, name, match, cols in [
        (risk, "gap2", ["method"], ["aurc"]),
        (
            policy,
            "gap3",
            ["method", "target_coverage"],
            ["coverage", "auto_recall", "fpr_accepted", "attack_recall_accepted"],
        ),
    ]:
        keys = ["experiment", "seed"] + match
        saved = pd.read_csv(PROP / (name + ".csv")).set_index(keys).sort_index()
        new = actual.set_index(keys).sort_index()
        pd.testing.assert_index_equal(saved.index, new.index)
        np.testing.assert_allclose(
            saved[cols], new[cols], atol=1e-12, rtol=0, equal_nan=True
        )
    save(
        "replay_gates.json",
        dict(
            historical=evaluate_gap2(risk, cfg["gap2"]),
            ranking=evaluate_gap2(alt, cfg["gap2"]),
            selective=evaluate_gap3(policy, cfg["gap3"]),
            actual_joint_pass=int(
                policy[policy.method == "qacs_three_signal"].joint_pass.sum()
            ),
        ),
    )


if __name__ == "__main__":
    run()

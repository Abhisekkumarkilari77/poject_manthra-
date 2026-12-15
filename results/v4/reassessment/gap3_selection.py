"""Matched RF comparisons, referral accounting and conditional uncertainty."""
from common import (
    P,
    KEY,
    ROOT,
    V3,
    MASKS,
    require,
    complete,
    compare,
    read,
    table,
    cached,
    runid,
    valid_source,
)
from measurement import metrics, split, eligible, combine, rank, prefix
from inference import directional, holm, legacy_contrasts
from gap2_fusion import calibrated
from run_v3_pipeline import (
    GroupClassRiskCalibrator,
    stable_tie_keys,
    source_threshold_at_level,
)
import numpy as np
import pandas as pd

LEVELS = P["H3"]["levels"]
ENDPOINTS = P["H3"]["endpoints"]
G3 = V3 / "gap3_ext/tables"
A, B, C = "A_frozen_source", "B_fixed_ranking", "C_unlabeled_target_quantile"
VERIFY_FIELDS = [
    "n_total",
    "n_accepted",
    "n_inspect",
    "coverage",
    "selective_risk",
    "fpr_accepted",
    "accepted_attack_recall",
    "overall_auto_attack_recall",
    "attack_inspection_rate",
    "attack_escape_rate",
    "tp_accepted",
    "fp_accepted",
    "fn_accepted",
    "inspected_attacks",
    "total_attacks",
]


def original_scores(s, t, r):
    valid_source(r.source_role)
    fit = GroupClassRiskCalibrator((r.wu, r.wd, r.wv))
    fit.fit(s["U"], s["D"], s["V"], s["label"], s["y"], eligible(s), s["group"])

    def predict(d):
        return fit.score_all(d["U"], d["D"], d["V"], d["label"], eligible(d))

    return predict(s), predict(t)


def policies(r, baseline, rows, additional, diagnostics):
    data = cached(r)
    s, t = split(data, "selection"), split(data, "target")
    valid_source(r.source_role)
    ok = eligible(t)
    y, p = t["y"], t["label"]
    ids = np.arange(len(y))
    key = dict(
        experiment=r.experiment,
        seed=r.seed,
        target=r.target,
        target_digest=r.target_digest,
    )
    ref = metrics(y, p, np.ones(len(y), bool))
    require(
        np.isclose(1 - r.accuracy, ref["selective_risk"])
        and np.isclose(r.fpr, ref["fpr_accepted"]),
        "RF mismatch",
    )
    baseline.append(
        dict(**key, method="ungated_rf", level=100, threshold=r.threshold, **ref)
    )
    ss, tt = original_scores(s, t, r)
    require(np.array_equal(tt["qacs_original"], t["R"]), "Original QACS scores changed")
    tt["confidence"] = 1 - np.maximum(t["p"], 1 - t["p"])
    tt["random"] = stable_tie_keys(ids, r.target, f"random_s{r.seed}").astype(float)
    tie = stable_tie_keys(ids, r.target, f"tie_s{r.seed}")
    original = r.experiment in ("E1", "E3")
    if not original:
        del tt["isotonic_group_class"]
    corrected = calibrated(s, r.source_role)
    w = corrected["weights"]
    fit = combine(t, w)
    diagnostics.append(
        dict(
            **key,
            frozen_wu=r.wu,
            frozen_wd=r.wd,
            frozen_wv=r.wv,
            correct_wu=w[0],
            correct_wd=w[1],
            correct_wv=w[2],
            stored_risk_unique=np.unique(t["R"][ok]).size,
            corrected_risk_unique=np.unique(fit[ok]).size,
            stored_tau=r.tau,
            corrected_tau=corrected["tau"],
            historical_arguments="standard"
            if original
            else "correct and hard reversed",
        )
    )
    uid = runid(r.experiment, r.seed)
    folder = V3 / ("gap3" if original else "gap3_ext") / "acceptance_masks"
    saved = dict(
        target_row_index=ids,
        target_group_hash=t["group"],
        target_digest=np.array(r.target_digest),
    )
    with np.load(folder / (uid + ".npz")) as archive:
        for name in ("target_row_index", "target_group_hash"):
            require(
                np.array_equal(archive[name], saved[name]),
                f"Row alignment {uid}/{name}",
            )

        def capture(protocol, name, level, mask, tau=np.nan):
            tag = f"{protocol[0]}_{name}_{level}"
            require(
                mask is not None and not mask[~ok].any(), f"Eligibility {uid}/{tag}"
            )
            require(np.array_equal(mask, archive[tag]), f"Acceptance mask {uid}/{tag}")
            saved[tag] = mask
            rows.append(
                dict(
                    **key,
                    method=name,
                    protocol=protocol,
                    level=level,
                    tau=tau,
                    **metrics(y, p, mask),
                )
            )

        for lvl in LEVELS:
            for method, score in tt.items():
                if method not in ("confidence", "random"):
                    for balanced in (
                        (False, True) if method == "qacs_original" else (True,)
                    ):
                        name = (
                            method + ("_group" if balanced else "_row")
                            if method == "qacs_original"
                            else method
                        )
                        tau = source_threshold_at_level(
                            ss[method], eligible(s), s["group"], lvl, balanced
                        )
                        capture(A, name, lvl, ok & (score <= tau), tau)
                capture(B, method, lvl, prefix(rank(score, ok, tie), len(y), lvl))
                if method != "random":
                    tau = float(np.quantile(score[ok], lvl / 100))
                    capture(C, method, lvl, ok & (score <= tau), tau)
            mask = prefix(rank(fit, ok, tie), len(y), lvl)
            saved[f"corrected_{lvl}"] = mask
            additional.append(
                dict(
                    **key,
                    method="source_recalibrated",
                    level=lvl,
                    **metrics(y, p, mask),
                )
            )
        require(
            set(archive.files)
            == {
                k
                for k in saved
                if not k.startswith("corrected_") and k != "target_digest"
            },
            "Unverified mask",
        )
    saved["actual_frozen"] = ok & (t["R"] <= r.tau)
    additional.append(
        dict(
            **key,
            method="saved_tau",
            level=np.nan,
            **metrics(y, p, saved["actual_frozen"]),
        )
    )
    np.savez_compressed(MASKS / (uid + ".npz"), **saved)


def secondary(df):
    rows = []
    for protocol in (B, C):
        for level in LEVELS:
            z = df[(df.protocol == protocol) & (df.level == level)]
            for cand in ("qacs_original", "logistic_group"):
                for base in (
                    ("random", "confidence") if protocol == B else ("confidence",)
                ):
                    for ep in ENDPOINTS:
                        for unit, n, e, p in legacy_contrasts(
                            z, "method", ep, base, cand, "less"
                        ):
                            rows.append(
                                dict(
                                    level_type=unit,
                                    protocol=protocol,
                                    coverage=level,
                                    candidate=cand,
                                    baseline=base,
                                    endpoint=ep,
                                    n=n,
                                    mean_diff_pp=e * 100,
                                    p_raw=p,
                                )
                            )
    out = holm(pd.DataFrame(rows), 72)
    compare(
        out,
        G3 / "h3_6dir_results.csv",
        ["level_type", "protocol", "coverage", "candidate", "baseline", "endpoint"],
    )
    table("h3_secondary", out)


def pair_rf(baseline, cand, lvl, ep):
    complete(baseline)
    z = complete(cand[cand.level == lvl])
    keys = KEY + ["target_digest"]
    pairs = baseline[keys + [ep]].merge(
        z[keys + [ep]], on=keys, validate="one_to_one", suffixes=("_rf", "_qacs")
    )
    complete(pairs)
    pairs["effect"] = pairs[ep + "_rf"] - pairs[ep + "_qacs"]
    return dict(
        level=lvl,
        endpoint=ep,
        rf_mean=baseline[ep].mean(),
        qacs_mean=z[ep].mean(),
        **directional(pairs, "H3"),
    )


def conditional_intervals(inv):
    """Joint paired bootstrap. One weight per unique group within each benchmark.

    A shared column of resampling weights follows a group into every method,
    direction and seed using it. The two CIC samples overlap only partially.
    """
    rng = np.random.default_rng(P["bootstrap"]["seed"])
    draws = P["bootstrap"]["draws"]
    total = np.zeros((draws, len(LEVELS), 2))
    for dataset, sub in inv.groupby("target"):
        blocks = []
        for r in sub.itertuples():
            t = split(cached(r), "target")
            y = t["y"]
            p = t["label"]
            g, idx = np.unique(t["group"], return_inverse=True)
            with np.load(MASKS / (runid(r.experiment, r.seed) + ".npz")) as z:
                masks = [np.ones(len(y), bool)] + [
                    z[f"B_qacs_original_{l}"] for l in LEVELS
                ]

            def counts(a):
                return np.bincount(idx, weights=a, minlength=len(g))

            blocks.append(
                (
                    g,
                    np.column_stack(
                        [
                            counts(m & v)
                            for m in masks
                            for v in (
                                (y != p),
                                np.ones(len(y), bool),
                                (y == 0) & (p == 1),
                                y == 0,
                            )
                        ]
                    ),
                )
            )
        universe = np.unique(np.concatenate([g for g, _ in blocks]))
        n = len(universe)
        matrix = np.zeros((n, len(blocks), 1 + len(LEVELS), 4))
        for i, (g, m) in enumerate(blocks):
            matrix[np.searchsorted(universe, g), i] = m.reshape(len(g), -1, 4)
        matrix = matrix.reshape(n, -1)
        for start in range(0, draws, 32):
            size = min(draws - start, 32)
            sample = rng.integers(n, size=(size, n))
            weights = np.stack([np.bincount(a, minlength=n) for a in sample]).astype(
                float
            )
            stats = (weights @ matrix).reshape(size, len(blocks), -1, 4)
            denom = stats[:, :, :, 1::2]
            rates = np.divide(
                stats[:, :, :, ::2],
                denom,
                out=np.full_like(denom, np.nan),
                where=denom > 0,
            )
            total[start : start + size] += (
                rates[:, :, :1, :] - rates[:, :, 1:, :]
            ).sum(axis=1) / len(inv)
        print(dataset, n, "feature groups resampled", flush=True)
    return total


def primary(inv, rf, qacs, sensitivity):
    main = []
    other = []
    boot = conditional_intervals(inv)
    for i, lvl in enumerate(LEVELS):
        for j, ep in enumerate(ENDPOINTS):
            x = boot[:, i, j]
            x = x[np.isfinite(x)]
            ci = np.quantile(x, [0.025, 0.975]) if len(x) else [np.nan, np.nan]
            main.append(
                dict(
                    **pair_rf(rf, qacs, lvl, ep),
                    conditional_lo=ci[0],
                    conditional_hi=ci[1],
                    valid_draws=len(x),
                )
            )
            other.append(pair_rf(rf, sensitivity, lvl, ep))
    table("h3_primary_6", holm(pd.DataFrame(main), P["H3"]["family"]))
    table("h3_recalibrated_sensitivity", holm(pd.DataFrame(other), P["H3"]["family"]))


def run():
    inv = complete(read("run_inventory"))
    baseline = []
    rows = []
    additional = []
    diagnostics = []
    for r in inv.itertuples():
        policies(r, baseline, rows, additional, diagnostics)
        print(r.experiment, r.seed, "masks verified", flush=True)
    rf = table("h3_rf_baseline", baseline)
    df = table("coverage_replay", rows)
    table("calibration_audit", diagnostics)
    alt = table("h3_policy_sensitivity", additional)
    compare(
        df,
        G3 / "coverage_6dir.csv",
        KEY + ["method", "protocol", "level"],
        VERIFY_FIELDS,
    )
    matched = table("matched_workload", df[df.protocol == B])
    qacs = matched[matched.method == "qacs_original"]
    dispositions = table(
        "attack_dispositions",
        pd.concat([rf.assign(protocol="ungated"), qacs], ignore_index=True),
    )
    cols = [
        "coverage",
        "selective_risk",
        "fpr_accepted",
        "overall_auto_attack_recall",
        "accepted_attack_recall",
        "attack_inspection_rate",
        "attack_escape_rate",
        "overall_auto_fpr",
    ]
    mean = table(
        "workload_summary", dispositions.groupby("level")[cols].mean().reset_index()
    )
    secondary(df)
    primary(inv, rf, qacs, alt[alt.method == "source_recalibrated"])
    from plots import workload

    workload(mean)
    from candidate import e3

    e3(dispositions)

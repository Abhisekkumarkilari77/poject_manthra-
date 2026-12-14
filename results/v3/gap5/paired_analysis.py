"""Pair validation, equal-weight reduction and inference for the fixed Gap 5 study."""
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from paired_replay import (
    OUT,
    ROOT,
    RUNS,
    CONDITIONS,
    ADV,
    FEATURES,
    INPUT_SHA,
    digest,
    sha,
    records,
    require,
    verify,
    write_json,
    noise_control,
    check_rows,
)

COS = "stability_cosine"
J3 = "stability_overlap_k3"
RANK = "stability_spearman"
GAP = "cond_fidelity_gap"
MEASURES = [
    COS,
    J3,
    "stability_overlap_k5",
    RANK,
    "intersection_over_k3",
    "intersection_over_k5",
    "clean_consistency_cosine",
    "consistency_cosine",
    "clean_fidelity_gap",
    GAP,
    "fidelity_degradation",
]
KEY = ["experiment", "seed", "condition"]
# Direction-specific clean fidelity and noise controls form one 16-test family.
TESTS = (
    [(ADV, "small_noise", metric) for metric in (COS, J3, RANK, GAP)]
    + [(ADV, "clean_target", GAP)]
    + [("cross_benchmark", "small_noise", metric) for metric in (COS, J3, RANK)]
)


def check_size(n_pairs, n_orig):
    require(100 <= n_orig <= n_pairs, "Insufficient pairs or distinct flows")


def completeness(table):
    expected = {(exp, seed, cond) for exp, seed in RUNS for cond in CONDITIONS}
    require(
        len(table) == len(expected)
        and set(table[KEY].itertuples(index=False, name=None)) == expected,
        "Expected 24 unique condition/run rows",
    )
    for r in table.itertuples():
        check_size(r.n_pairs, r.distinct_orig_flow_ids)
        require(
            r.n_pairs == (2400 if r.condition == ADV else 200) and r.distinct_orig_flow_ids == 200,
            "Incomplete fixed cohort",
        )


def check_lineage(g, meta):
    for k in (
        "run_id",
        "experiment",
        "seed",
        "model_hash",
        "feature_mapping_hash",
        "bg_sha256",
        "bg_hash",
    ):
        require(g[k].eq(meta[k]).all(), "Inconsistent " + k)
    require(g.comparison_bg_sha256.eq(meta["bg_sha256"]).all(), "Paired background mismatch")
    require(
        meta["bg_sha256"][:16] == meta["bg_hash"]
        and meta["features"] == FEATURES
        and meta["n_estimators"] == 200
        and meta["max_bg"] == 200
        and meta["data_mode"] == "real"
        and meta["input_file_sha256"] == INPUT_SHA,
        "Lineage contract violation",
    )


def check_alignment(a, raw):
    require(
        a.record_index.is_unique and set(a.record_index) == set(raw.record_index),
        "Missing or duplicated row IDs",
    )
    source = raw.set_index("record_index").loc[a.record_index]
    for col in ("orig_flow_id", "target_group_hash", "seed", "experiment"):
        require(np.array_equal(source[col].to_numpy(), a[col].to_numpy()), "Mismatched " + col)
    require(
        np.array_equal(a.comparison_input_sha256.to_numpy(), source.scored_input_sha256.to_numpy()),
        "Mismatched comparison hash",
    )


def validate_one(key, raw, m):
    from src.evaluation.replay import load_bundle, canonical_digest
    from sklearn.neighbors import NearestNeighbors

    exp, seed = key
    tag = f"{exp}_s{seed}"
    manifest = OUT / f"phase1/{tag}.json"
    path = OUT / f"phase2/{tag}.csv"
    seals = json.loads(path.with_suffix(".json").read_text())
    require(
        digest(path) == seals["csv_sha256"] and digest(manifest) == seals["lineage_sha256"],
        "Modified pair table or explainer identity",
    )
    meta = json.loads(manifest.read_text())
    require(
        (meta["experiment"], meta["seed"]) == key
        and meta["background_partition"] == "source_train"
        and meta["top_k"] == [3, 5]
        and meta["output"] == "probability"
        and meta["perturbation"] == "interventional",
        "Unexpected explainer configuration",
    )
    require(
        meta["manifest_sha256"] == canonical_digest(m)
        and meta["preprocessor_sha256"] == m["output_hashes"]["model_preprocessor"],
        "Stale parent",
    )
    bundle, test = load_bundle(m, ROOT)
    require(all(meta[k] == v for k, v in bundle["lineage"].items()), "Unexpected parent identity")
    train, fval = bundle["s_train"], bundle["s_fval"]
    bg = train.X[np.random.default_rng(seed).choice(len(train.X), 200, replace=False)]
    require(sha(bg) == meta["bg_sha256"], "Unexpected source background")
    df = pd.read_csv(path, dtype={"target_group_hash": str, "bg_hash": str})
    require(
        set(df.condition) == set(CONDITIONS)
        and len(df) == 3000
        and df.exclusion_code.eq("included").all(),
        "Incomplete run",
    )
    check_lineage(df, meta)
    require(np.isfinite(df[MEASURES].values).all(), "Nonfinite pair metrics")
    require(
        np.allclose(df.clean_fidelity_gap - df[GAP], df.fidelity_degradation, atol=1e-10),
        "Unpaired deletion masks or invalid fidelity gap",
    )
    for name in [
        "clean_input_sha256",
        "comparison_input_sha256",
        "clean_phi_sha256",
        "comparison_phi_sha256",
    ]:
        require(df[name].str.fullmatch("[a-f0-9]{64}").all(), "Bad digest")
    a = df[df.condition == ADV]
    require(
        a.comparison_id.eq(a.orig_flow_id).all()
        and df.loc[df.condition != ADV, "record_index"].eq(-1).all(),
        "Invalid comparison identifiers",
    )
    compare = raw[(raw.experiment == exp) & (raw.seed == seed)]
    check_rows(test.raw, test.y, compare, meta["model_hash"])
    check_alignment(a, compare)
    ids = np.unique(compare.orig_flow_id)
    require(
        len(ids) == 200 and a.groupby("orig_flow_id").size().eq(12).all(), "Missing repetitions"
    )
    target = df[df.condition != "clean_source"]
    require(target.orig_flow_id.isin(ids).all(), "Unexpected target flow ID")
    require(target.reference_partition.eq("target_test").all(), "Wrong clean reference")
    hashes = {i: sha(test.raw.iloc[i].to_numpy()) for i in ids}
    require(
        target.orig_flow_id.map(hashes).eq(target.clean_input_sha256).all(), "Wrong clean input"
    )
    for field in ["clean_phi_sha256", "clean_fidelity_gap", "target_group_hash"]:
        require(
            target.groupby("orig_flow_id")[field].nunique().eq(1).all(), "Inconsistent " + field
        )
    identity = np.random.default_rng(seed + 20000).choice(len(fval.X), 200, replace=False)
    nearest = NearestNeighbors(n_neighbors=1, algorithm="brute", n_jobs=1).fit(fval.X)
    match = nearest.kneighbors(test.X[ids], return_distance=False).ravel()
    noise = noise_control(test.raw.iloc[ids].reset_index(drop=True), seed)
    for name, original, other, frame in [
        ("clean_source", identity, identity, fval.raw.iloc[identity]),
        ("small_noise", ids, ids, noise),
        ("cross_benchmark", ids, match, fval.raw.iloc[match]),
    ]:
        block = df[df.condition == name]
        require(
            block.orig_flow_id.is_unique and set(block.orig_flow_id) == set(original),
            "Bad control IDs",
        )
        block = block.set_index("orig_flow_id").loc[original]
        require(
            np.array_equal(block.comparison_id, other)
            and np.array_equal(block.comparison_input_sha256, [sha(x) for x in frame.to_numpy()]),
            "Swapped control observations",
        )
        if name == "clean_source":
            require(
                block.reference_partition.eq("source_fval").all()
                and block.clean_input_sha256.eq(block.comparison_input_sha256).all()
                and block.clean_phi_sha256.eq(block.comparison_phi_sha256).all()
                and block.fidelity_degradation.eq(0).all(),
                "Failed source identity check",
            )
    meta.update(seals)
    return meta, df


def collapse(pairs):
    # Match at seed level first. Each original row has exactly 12 recorded comparisons.
    x = pairs[pairs.condition != "clean_source"]
    require(
        x.groupby(["experiment", "orig_flow_id"]).target_group_hash.nunique().eq(1).all(),
        "Different groups for the same original ID",
    )
    keys = ["experiment", "seed", "orig_flow_id", "target_group_hash"]
    cols = [COS, J3, RANK, GAP, "clean_fidelity_gap"]
    # A repeated clean value must match before reduction. Averaging identical
    # floating-point numbers over different group sizes can create small drift.
    require(
        x.groupby(keys).clean_fidelity_gap.nunique().eq(1).all(), "Mismatched reference fidelity"
    )
    reducers = {k: "mean" for k in cols}
    reducers["clean_fidelity_gap"] = "first"
    units = x.groupby(keys + ["condition"], as_index=False).agg(reducers)
    require(units.groupby(keys).size().eq(3).all(), "Missing within-seed control")
    return units.groupby(
        ["experiment", "orig_flow_id", "target_group_hash", "condition"], as_index=False
    ).agg(**{k: (k, "mean") for k in cols}, n_seeds=("seed", "nunique"))


def signed_test(diff, rng):
    v = np.asarray(diff, dtype=float)
    require(np.isfinite(v).all() and len(v) >= 100, "Insufficient matched values")
    v = np.round(v, 12)
    nz = int(np.count_nonzero(v))
    if nz:
        test = wilcoxon(v, alternative="two-sided", zero_method="wilcox", method="auto")
        p, w = float(test.pvalue), float(test.statistic)
    else:
        p, w = 1.0, 0.0
    require(np.isfinite(p), "Invalid test")
    samples = np.concatenate(
        [rng.choice(v, (250, len(v)), replace=True).mean(axis=1) for _ in range(20)]
    )
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return dict(
        n_units=len(v),
        n_zero=len(v) - nz,
        n_missing=0,
        wilcoxon_w=w,
        p_raw=p,
        mean_degradation=v.mean(),
        median_degradation=np.median(v),
        ci95_low=lo,
        ci95_high=hi,
    )


def holm(values):
    p = np.asarray(values, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    adj[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adj


def tests(flow, grouped=False):
    rng = np.random.default_rng(20261214)
    rows = []
    for exp, d in flow.groupby("experiment"):
        for condition, baseline, metric in TESTS:
            wide = d.pivot(
                index=["orig_flow_id", "target_group_hash"], columns="condition", values=metric
            )
            if baseline == "clean_target":
                control = (
                    d[d.condition == ADV]
                    .set_index(["orig_flow_id", "target_group_hash"])
                    .clean_fidelity_gap
                )
            else:
                control = wide[baseline]
            delta = control - wide[condition]
            if grouped:
                delta = delta.groupby(level="target_group_hash").mean()
            rows.append(
                dict(
                    experiment=exp,
                    condition=condition,
                    baseline=baseline,
                    metric=metric,
                    unit="feature_group" if grouped else "flow",
                    n_distinct_flows=len(wide),
                    independent_cohorts_n=1,
                    primary=(condition == ADV and metric == COS),
                    **signed_test(delta, rng),
                )
            )
    ans = pd.DataFrame(rows)
    require(len(ans) == 16, "Incomplete Holm family")
    ans["p_holm"] = holm(ans.p_raw)
    ans["degraded"] = (ans.p_holm < 0.05) & (ans.mean_degradation > 0) & (ans.ci95_low > 0)
    return ans


def verdict(primary, sensitivity):
    def support(frame):
        rows = frame[frame.primary]
        return set(rows.loc[rows.degraded, "experiment"])

    main, check = support(primary), support(sensitivity)
    if main == check == {"E1", "E3"}:
        return "supported"
    if not main and not check:
        return "unsupported"
    return "inconclusive"


def analyse():
    from src.evaluation.replay import sealed_runs
    from paired_report import publish

    verify()
    runs = sealed_runs(ROOT)
    source = records()
    meta, frames = zip(*(validate_one(key, source, runs[key]) for key in RUNS))
    require(
        len({m["feature_mapping_hash"] for m in meta}) == 1
        and len({m["run_id"] for m in meta}) == 6,
        "Inconsistent mapping or run identities",
    )
    require(len({m["shap_version"] for m in meta}) == 1, "Mixed explainer versions")
    for exp in ["E1", "E3"]:
        require(
            len({m["target_cohort_sha256"] for m in meta if m["experiment"] == exp}) == 1,
            "Target ID spaces differ",
        )
    write_json(OUT / "phase1/explainer_lineage.json", list(meta))
    all_pairs = pd.concat(frames, ignore_index=True)
    require(
        all_pairs[all_pairs.condition == ADV].record_index.nunique() == len(source),
        "Coverage mismatch",
    )
    require(
        all_pairs.groupby(["experiment", "seed", "clean_input_sha256"])
        .clean_phi_sha256.nunique()
        .eq(1)
        .all(),
        "Clean attribution inconsistency",
    )
    for key in ("clean", "comparison"):
        require(
            not all_pairs[key + "_phi_sha256"].eq(sha(np.zeros(6))).any(),
            "Zero attribution vector requires a separate cosine missingness policy",
        )
    summary = []
    for key, g in all_pairs.groupby(KEY):
        summary.append(
            dict(
                zip(KEY, key),
                n_pairs=len(g),
                distinct_orig_flow_ids=g.orig_flow_id.nunique(),
                distinct_comparison_inputs=g.comparison_input_sha256.nunique(),
                comparison_partition={
                    "clean_source": "source_fval",
                    "cross_benchmark": "source_fval",
                    "small_noise": "noisy_target",
                    ADV: "fixed_comparison",
                }[key[-1]],
                **{
                    k: g[k].iloc[0]
                    for k in ("model_hash", "feature_mapping_hash", "bg_sha256", "run_id")
                },
                **g[MEASURES].mean().to_dict(),
            )
        )
    totals = pd.DataFrame(summary)
    completeness(totals)
    inventory = (
        all_pairs.assign(
            same_input=all_pairs.clean_input_sha256.eq(all_pairs.comparison_input_sha256),
            same_attribution=all_pairs.clean_phi_sha256.eq(all_pairs.comparison_phi_sha256),
        )
        .groupby(KEY, as_index=False)
        .agg(
            n_pairs=("orig_flow_id", "size"),
            distinct_orig_flow_ids=("orig_flow_id", "nunique"),
            distinct_clean_inputs=("clean_input_sha256", "nunique"),
            distinct_comparison_inputs=("comparison_input_sha256", "nunique"),
            distinct_comparison_ids=("comparison_id", "nunique"),
            unchanged_inputs=("same_input", "sum"),
            unchanged_attributions=("same_attribution", "sum"),
        )
    )
    inventory.to_csv(OUT / "phase2/pair_inventory.csv", index=False)
    clean = all_pairs[all_pairs.condition == "small_noise"][
        [
            "experiment",
            "seed",
            "orig_flow_id",
            "target_group_hash",
            "clean_input_sha256",
            "clean_phi_sha256",
            "clean_fidelity_gap",
            "bg_sha256",
            "model_hash",
        ]
    ]
    clean.to_csv(OUT / "phase2/clean_target_references.csv", index=False)
    for folder in ("phase3", "phase4", "figures"):
        (OUT / folder).mkdir(exist_ok=True)
    totals.to_csv(OUT / "phase3/shap_reliability_v3.csv", index=False)
    # Long summary: two directions x four conditions x three descriptive statistics.
    agg = totals.groupby(["experiment", "condition"])[MEASURES].agg(["mean", "std", "median"])
    agg.columns.names = ["metric", "statistic"]
    agg.stack("statistic", future_stack=True).reset_index().to_csv(
        OUT / "phase3/shap_reliability_summary_v3.csv", index=False
    )
    flow = collapse(all_pairs)
    flow.to_csv(OUT / "phase4/flow_means.csv", index=False)
    main, sens = tests(flow), tests(flow, True)
    main.to_csv(OUT / "phase4/h5_statistical_results.csv", index=False)
    sens.to_csv(OUT / "phase4/h5_group_sensitivity.csv", index=False)
    result = verdict(main, sens)
    verify()
    publish(totals, main, sens, result)
    print("H5", result, "pairs", len(all_pairs), flush=True)


if __name__ == "__main__":
    analyse()
    verify()

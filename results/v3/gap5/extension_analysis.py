"""Validate the paired records and run the six primary H5 contrasts per unit."""
from pathlib import Path
import sys
from itertools import product
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from paired_replay import (
    CONDITIONS,
    ADV,
    FEATURES,
    INPUT_SHA,
    require,
    digest,
    sha,
    ROOT,
)
from paired_analysis import (
    KEY,
    MEASURES,
    COS,
    collapse,
    signed_test,
    holm,
    check_alignment,
)

V3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V3 / "gap4"))
from extension_audit import SEEDS, NEW, LOCK, load, write, verify

OUT = V3 / "gap5_ext"
EXPS = tuple(f"E{i}" for i in range(1, 7))


def validate_pairs(e, s, g, archive, meta):
    expected = {k: 2400 if k == ADV else 200 for k in CONDITIONS}
    require(
        g.groupby("condition").size().to_dict() == expected
        and g.exclusion_code.eq("included").all(),
        "Cell sizes",
    )
    require(g.groupby("condition").orig_flow_id.nunique().eq(200).all(), "Flow counts")
    for k in (
        "experiment",
        "seed",
        "model_hash",
        "run_id",
        "feature_mapping_hash",
        "bg_sha256",
        "bg_hash",
    ):
        require(g[k].eq(meta[k]).all(), "Provenance " + k)
    require(
        meta["experiment"] == e
        and meta["seed"] == s
        and meta["features"] == FEATURES
        and meta["data_mode"] == "real"
        and meta["n_estimators"] == 200
        and meta["max_bg"] == 200
        and meta["background_partition"] == "source_train"
        and meta["bg_hash"] == meta["bg_sha256"][:16]
        and g.comparison_bg_sha256.eq(meta["bg_sha256"]).all(),
        "Background or run",
    )
    require(np.isfinite(g[MEASURES].values).all(), "Nonfinite measures")
    require(
        np.allclose(
            g.clean_fidelity_gap - g.cond_fidelity_gap,
            g.fidelity_degradation,
            atol=1e-10,
        ),
        "Deletion identity",
    )
    a = g[g.condition == ADV]
    require(a.groupby("orig_flow_id").size().eq(12).all(), "Repeated observations")
    check_alignment(a, archive)
    require(a.model_hash.eq(archive.model_hash.iloc[0]).all(), "Forest mismatch")
    clean = g[g.condition == "clean_source"]
    require(
        clean.clean_input_sha256.eq(clean.comparison_input_sha256).all()
        and clean.clean_phi_sha256.eq(clean.comparison_phi_sha256).all()
        and clean.fidelity_degradation.eq(0).all(),
        "Identity control",
    )
    target = g[g.condition != "clean_source"]
    require(
        target.orig_flow_id.nunique() == 200
        and target.reference_partition.eq("target_test").all(),
        "Mismatched controls",
    )
    for col in (
        "target_group_hash",
        "clean_input_sha256",
        "clean_phi_sha256",
        "clean_fidelity_gap",
    ):
        require(
            target.groupby("orig_flow_id")[col].nunique().eq(1).all(), "Unpaired " + col
        )
    for col in ("clean_phi_sha256", "comparison_phi_sha256"):
        require(
            g[col].str.fullmatch("[0-9a-f]{64}").all()
            and g[col].ne(sha(np.zeros(6))).all(),
            "Missing explanations",
        )


def read_pairs(frame, signature):
    records = []
    frames = []
    for e, s in product(EXPS, SEEDS):
        tag = f"{e}_s{s}"
        root = OUT if e in NEW else V3 / "gap5"
        path = root / f"phase2/{tag}.csv"
        sealed = load(path.with_suffix(".json"))
        mf = root / f"phase1/{tag}.json"
        require(
            digest(mf) == sealed["lineage_sha256"]
            and digest(path) == sealed["csv_sha256"],
            "Broken pair seal " + tag,
        )
        m = load(mf)
        if e in NEW:
            require(
                m["identity"] == signature
                and m["noise_sd"] == 0.05
                and m["model_hash"] == load(LOCK)["models"][tag]["model_hash"],
                "Stale extension " + tag,
            )
        else:
            require(m["input_file_sha256"] == INPUT_SHA, "Historical input")
        g = pd.read_csv(path, dtype={"bg_hash": str, "target_group_hash": str})
        compare = frame[(frame.experiment == e) & (frame.seed == s)]
        validate_pairs(e, s, g, compare, m)
        records.append(
            dict(
                experiment=e,
                seed=s,
                pairs=len(g),
                model_hash=m["model_hash"],
                background=m["bg_sha256"],
                max_bg=m["max_bg"],
                shap_version=m["shap_version"],
                unique_scaled_inputs=m["unique_scaled_inputs"],
                **m.get("verification", {}),
                **sealed,
            )
        )
        frames.append(g)
    pairs = pd.concat(frames, ignore_index=True)
    observed = pairs[pairs.condition == ADV].record_index
    require(
        len(pairs) == 54000
        and len(observed) == 43200
        and observed.is_unique
        and set(observed) == set(frame.record_index),
        "Incomplete coverage",
    )
    return pairs, pd.DataFrame(records)


def infer(flow):
    rows = []
    for unit in ("flow", "feature_group"):
        rng = np.random.default_rng(20261214)
        family = []
        for exp, g in flow.groupby("experiment"):
            pivot = g.pivot(
                index=["orig_flow_id", "target_group_hash"],
                columns="condition",
                values=COS,
            )
            d = pivot.small_noise - pivot[ADV]
            require(d.notna().all(), "Missing pairs")
            if unit == "feature_group":
                d = d.groupby(level="target_group_hash").mean()
            family.append(
                dict(
                    experiment=exp,
                    unit=unit,
                    condition=ADV,
                    baseline="small_noise",
                    metric=COS,
                    n_distinct_flows=len(pivot),
                    **signed_test(d, rng),
                )
            )
        require(len(family) == 6, "Incomplete H5 family")
        z = pd.DataFrame(family)
        z["p_holm"] = holm(z.p_raw)
        z["degraded"] = (z.p_holm < 0.05) & (z.mean_degradation > 0) & (z.ci95_low > 0)
        rows.append(z)
    return pd.concat(rows, ignore_index=True)


def chart(summary, tests):
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12, 5), width_ratios=(1.3, 1), layout="constrained"
    )
    colors = ["#7C8EA2", "#117C79", "#4265A6", "#B65324"]
    keys = ["Source identity", "Small noise", "Cross-benchmark", "Archived comparison"]
    values = summary.pivot(index="experiment", columns="condition", values=COS).loc[
        list(EXPS)
    ]
    y = np.arange(6)
    for c, color, label in zip(CONDITIONS, colors, keys):
        left.scatter(values[c], y, s=64, color=color, label=label, zorder=3)
    left.set_xlim(min(0, values.min().min() - 0.04), 1.08)
    left.set_title("Mean SHAP cosine similarity", loc="left", fontweight="bold")
    left.legend(
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
        fontsize=9,
    )
    for i, (unit, label) in enumerate(
        (("flow", "Flow"), ("feature_group", "Feature group"))
    ):
        z = tests[tests.unit == unit].set_index("experiment").loc[list(EXPS)]
        right.errorbar(
            z.mean_degradation,
            y + (i - 0.5) * 0.22,
            xerr=[z.mean_degradation - z.ci95_low, z.ci95_high - z.mean_degradation],
            fmt="o",
            capsize=3,
            color=colors[1 + 2 * i],
            label=label,
        )
    right.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.11))
    right.set_title(
        "Paired cosine loss and 95% intervals", loc="left", fontweight="bold"
    )
    right.axvline(0, color="#666666", lw=0.8)
    for ax in (left, right):
        ax.set_yticks(y, EXPS)
        ax.set_ylim(5.6, -0.6)
        ax.grid(axis="x", alpha=0.2)
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(OUT / "figures/shap_reliability_6dir.png", dpi=150)
    plt.close(fig)


def report(frame, signature):
    for name in ("phase3", "phase4", "figures", "manifests"):
        (OUT / name).mkdir(parents=True, exist_ok=True)
    pairs, audit = read_pairs(frame, signature)
    cells = []
    for key, g in pairs.groupby(KEY):
        cells.append(
            dict(
                zip(KEY, key),
                n_pairs=len(g),
                distinct_orig_flow_ids=g.orig_flow_id.nunique(),
                distinct_comparison_inputs=g.comparison_input_sha256.nunique(),
                **{
                    k: g[k].iloc[0]
                    for k in (
                        "model_hash",
                        "bg_sha256",
                        "run_id",
                        "feature_mapping_hash",
                    )
                },
                **g[MEASURES].mean().to_dict(),
            )
        )
    cells = pd.DataFrame(cells)
    require(len(cells) == 72 and cells.n_pairs.sum() == 54000, "Incomplete grid")
    prior = pd.read_csv(V3 / "gap5/phase3/shap_reliability_v3.csv")
    np.testing.assert_allclose(
        cells[~cells.experiment.isin(NEW)].sort_values(KEY)[MEASURES],
        prior.sort_values(KEY)[MEASURES],
        atol=1e-10,
    )
    summary = cells.groupby(["experiment", "condition"], as_index=False)[
        MEASURES
    ].mean()
    flow = collapse(pairs)
    tests = infer(flow)
    for df, path in (
        (cells, "phase3/shap_reliability_6dir"),
        (summary, "phase3/shap_reliability_summary_6dir"),
        (flow, "phase4/flow_means_6dir"),
        (tests, "phase4/h5_6dir_statistical_results"),
        (audit, "manifests/pair_lineage"),
    ):
        df.to_csv(OUT / (path + ".csv"), index=False, lineterminator="\n")
    chart(summary, tests)
    write(OUT / "manifests/protected_files_verification.json", verify())
    print(
        tests[
            ["experiment", "unit", "n_units", "mean_degradation", "p_holm", "degraded"]
        ].to_string(index=False)
    )
    print(len(cells), "cells", len(pairs), "pairs", len(flow) // 3, "matched flow IDs")


if __name__ == "__main__":
    from run_v3_gap5_ext import archive, fingerprint

    report(archive(), fingerprint())

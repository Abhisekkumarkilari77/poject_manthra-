"""Reporting for the fixed-cohort explanation audit."""
import json

from paired_replay import OUT, ADV, write_json, digest
from paired_analysis import COS, J3, GAP, RANK

LABELS = {
    "clean_source": "Source identity",
    "small_noise": "Ordinary noise",
    "cross_benchmark": "Source neighbour",
    ADV: "Archived adversarial",
}
ENDPOINTS = {
    COS: "Cosine similarity",
    J3: "Top-3 Jaccard",
    RANK: "Spearman correlation",
    GAP: "Deletion gap",
}


def figure(table):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    colors = {"E1": "#086F72", "E3": "#9F4724"}
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.3))
    fig.subplots_adjust(left=0.19, right=0.965, top=0.79, bottom=0.16, hspace=0.62, wspace=0.50)
    fig.text(
        0.035,
        0.93,
        "How stable are the forest explanations?",
        size=20,
        weight="bold",
        color="#173244",
    )
    fig.text(
        0.035,
        0.879,
        "Points show individual seeds. The diamond is the three-seed mean. "
        "The source identity comparison is a sanity check.",
        size=11,
        color="#435D68",
    )
    for ax, metric in zip(axes.flat, ENDPOINTS):
        ax.set_title(ENDPOINTS[metric], loc="left", fontsize=12, pad=10, fontweight="bold")
        for y, name in enumerate(LABELS):
            for e, dy in [("E1", -0.14), ("E3", 0.14)]:
                v = table[(table.experiment == e) & (table.condition == name)][metric]
                ax.scatter(v, [y + dy] * len(v), s=29, color=colors[e], alpha=0.42, lw=0, zorder=2)
                ax.scatter(
                    v.mean(),
                    y + dy,
                    marker="D",
                    color=colors[e],
                    s=55,
                    edgecolor="white",
                    lw=0.7,
                    zorder=3,
                )
        ax.set_yticks(range(4), list(LABELS.values()), fontsize=9)
        ax.set_ylim(3.55, -0.55)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DAE2E6", lw=0.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors="#374C58", labelsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.margins(x=0.11)
        if metric != GAP:
            ax.set_xticks([0.4, 0.55, 0.7, 0.85, 1.0])
            ax.set_xlim(min(0.37, table[metric].min() - 0.03), 1.03)
    fig.text(0.035, 0.079, "E1   CIC to UNSW", color=colors["E1"], weight="bold", size=11)
    fig.text(0.245, 0.079, "E3   UNSW to CIC", color=colors["E3"], weight="bold", size=11)
    fig.text(
        0.035,
        0.031,
        "Deletion gap uses absolute changes in forest probability. "
        "Repeated observations share a clean reference. See the paired tests for inference.",
        size=10,
    )
    fig.savefig(OUT / "figures/shap_reliability_v3.png", dpi=180, facecolor="white")
    plt.close(fig)


def publish(table, main, sens, verdict):
    figure(table)
    meta = json.loads((OUT / "phase1/explainer_lineage.json").read_text())
    r = [
        "# Gap 5 V3 | Matched SHAP explanation reliability",
        "",
        f"**H5 is {verdict} under the specified two-cohort rule.** "
        "The primary endpoint is the additional reduction in cosine similarity relative to ordinary noise. "
        "Positive differences indicate less stable explanations for the archived condition. "
        "The findings concern the existing evaluation records only.",
        "",
        "## Primary results",
        "",
        "| Direction | Unit | Count | Mean difference | 95% CI | Median | Holm p | Meets criterion |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for data in [main, sens]:
        for t in data[data.primary].itertuples():
            r.append(
                f'| {t.experiment} | {t.unit.replace("_"," ")} | {t.n_units} | {t.mean_degradation:.5f} '
                f"| [{t.ci95_low:.5f}, {t.ci95_high:.5f}] | {t.median_degradation:.5f} "
                f'| {t.p_holm:.4g} | {"Yes" if t.degraded else "No"} |'
            )
    losses = main[(main.metric == GAP) & (main.baseline == "clean_target")]
    r += [
        "",
        "For these records, the paired changes in deletion gap (archived minus matched clean) "
        + " and ".join(f"were {-t.mean_degradation:+.5f} in {t.experiment}" if i == 0
                       else f"{-t.mean_degradation:+.5f} in {t.experiment}"
                       for i, t in enumerate(losses.itertuples()))
        + ". A loss in explanation similarity does not imply a decline on every fidelity measure. "
        "The ordinary-noise control is not matched for perturbation size. The comparison cannot "
        "isolate the effect of intent from the magnitude and distribution of changes.",
        "",
        "E1 trains on CIC-IDS2017 and evaluates UNSW-NB15. E3 reverses the direction. "
        "There is one independent target cohort per direction. Seeds reuse these cohorts. "
        "The primary test averages repeated records within each flow and seed, then averages available seeds per flow. "
        "The sensitivity analysis additionally averages within the six-decimal feature groups to limit duplicate weighting.",
        "",
        "The paired test uses signed ranks. Intervals describe the mean paired difference and are pointwise. "
        "The [analysis protocol](H5_PROTOCOL.md) defines the 16-test Holm family, "
        "5,000 bootstrap resamples and the directional decision rule. "
        "A confidence interval and a signed-rank p-value can disagree because they target different summaries.",
        "",
        "## Coverage and lineage",
        "",
        f"All {len(table)} condition/run cells were measured. Each has 200 distinct original row IDs. "
        f"The {int(table.n_pairs.sum()):,} pairs comprise 1,200 source identity comparisons, "
        "1,200 noise controls, 1,200 source-neighbour matches and 14,400 archived comparisons. "
        "The 1,200 clean target references are shared by the three target conditions. "
        "The source identity control uses a separate population. No unmatched row was imputed or silently dropped. "
        "The [pair inventory](phase2/pair_inventory.csv) distinguishes repeated inputs, row IDs and unchanged attributions.",
        "",
        f'Each seed uses a single interventional TreeSHAP probability explainer (SHAP {meta[0]["shap_version"]}) '
        "for its frozen 200-tree forest, with the same 200 source training rows for both sides of every pair. "
        "Background identities are local to the parent model. The feature mapping is shared across all six. "
        "Identical transformed inputs reuse their attribution only within that explainer. "
        "The forest explanation does not describe the subsequent probability calibrator or inspection policy.",
        "",
        "Each [run ledger](phase2/) identifies the comparison by the zero-based CSV record index in the pinned archive, "
        "excluding the header. Negative indices mark the controls. Scored-input hashes follow the archive’s float32 convention. "
        "The clean row ID, its feature group, both input and attribution digests, parent identities and paired metrics "
        "are retained. [Explainer lineage](phase1/explainer_lineage.json) records full fingerprints.",
        "",
        "## Descriptive results",
        "",
        "![SHAP metrics across controls and conditions](figures/shap_reliability_v3.png)",
        "",
        "Unweighted means across three seeds per direction. Top-k columns are Jaccard indices.",
        "",
        "| Direction | Condition | Cosine | Top 3 | Top 5 | Spearman | Consistency | Clean gap | Condition gap |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for e in ("E1", "E3"):
        for c, label in LABELS.items():
            g = table[(table.condition == c) & (table.experiment == e)]
            values = [
                g[k].mean()
                for k in (
                    COS,
                    J3,
                    "stability_overlap_k5",
                    RANK,
                    "consistency_cosine",
                    "clean_fidelity_gap",
                    GAP,
                )
            ]
            r.append(
                "| " + e + " | " + label + " | " + " | ".join(f"{x:.4f}" for x in values) + " |"
            )
    r += [
        "",
        "The small-noise control uses 5% relative Gaussian noise with nonnegative clipping and integer packet counts. "
        "Rounding and zero values can leave some controls unchanged. "
        "The source-neighbour condition compares different observations and can reuse source examples. "
        "Clean source is an identity check and never serves as the target reference. "
        "With only six features, top-five sets share at least four features. Their minimum Jaccard is 4/6. "
        "The existing intersection-over-k measure is also saved under separate names.",
        "",
        "Consistency uses five neighbours within each condition, excluding the observation itself. "
        "Repeated inputs and shared source matches can inflate this diagnostic. "
        "Deletion gap measures the extra absolute change in forest probability for the top three features "
        "versus three random features. Reference values and masks are identical within each pair. "
        "Masking related features can produce unrealistic combinations, so this is a model sensitivity measure.",
        "",
        "## Secondary endpoints",
        "",
        "| Direction | Comparison vs reference | Endpoint | Mean loss | 95% CI | Holm p |",
        "|---|---|---|---:|---:|---:|",
    ]
    for t in main[~main.primary].itertuples():
        baseline = LABELS.get(t.baseline, "Clean target")
        r.append(
            f"| {t.experiment} | {LABELS[t.condition]} vs {baseline} | {ENDPOINTS[t.metric]} "
            f"| {t.mean_degradation:.5f} | [{t.ci95_low:.5f}, {t.ci95_high:.5f}] | {t.p_holm:.4g} |"
        )
    r += [
        "",
        "All losses equal reference minus comparison. The secondary endpoints do not determine H5. "
        "The [full signed-rank results](phase4/h5_statistical_results.csv) and "
        "[group sensitivity checks](phase4/h5_group_sensitivity.csv) include raw p-values and counts.",
        "",
        "## Reproduction and scope",
        "",
        "Run `python -B results/v3/gap5/paired_replay.py` from the project root. "
        "Use `--resume` to read completed ledgers and compute missing runs. "
        "Run `python -B results/v3/gap5/paired_analysis.py` to revalidate the saved pairs and rebuild summaries. "
        "See [24 run-level measurements](phase3/shap_reliability_v3.csv), "
        "[24 descriptive rows](phase3/shap_reliability_summary_v3.csv) and "
        "[file verification](manifests/protected_files_verification.json). "
        "Descriptive rows cover two directions, four conditions and three statistics (mean, sample SD, median).",
        "",
        "The earlier [source-control audit](verified_conditions.csv) used different samples and remains separate. "
        "The central hypothesis table and prior releases were preserved. "
        "This local conclusion concerns explanation stability within the sampled cohorts. "
        "It does not establish classifier robustness or generalisation to an independent network.",
    ]
    (OUT / "GAP5_V3_SCIENTIFIC_VALIDATION_REPORT.md").write_text(
        "\n".join(r) + "\n", encoding="utf8"
    )
    write_json(
        OUT / "phase4/verdict.json",
        dict(
            hypothesis="H5",
            outcome=verdict,
            n_primary_directions=2,
            independent_cohorts_per_direction=1,
            n_pairs=int(table.n_pairs.sum()),
            n_cells=len(table),
            protocol_sha256=digest(OUT / "H5_PROTOCOL.md"),
        ),
    )

# Gap 5 V3 | Matched SHAP explanation reliability

**H5 is supported under the specified two-cohort rule.** The primary endpoint is the additional reduction in cosine similarity relative to ordinary noise. Positive differences indicate less stable explanations for the archived condition. The findings concern the existing evaluation records only.

## Primary results

| Direction | Unit | Count | Mean difference | 95% CI | Median | Holm p | Meets criterion |
|---|---|---:|---:|---:|---:|---:|---|
| E1 | flow | 597 | 0.42328 | [0.40343, 0.44320] | 0.36567 | 2.524e-97 | Yes |
| E3 | flow | 598 | 0.41829 | [0.39723, 0.44015] | 0.35139 | 3.242e-97 | Yes |
| E1 | feature group | 224 | 0.29467 | [0.27215, 0.32114] | 0.26768 | 4.774e-37 | Yes |
| E3 | feature group | 435 | 0.45863 | [0.43519, 0.48270] | 0.42630 | 7.097e-71 | Yes |

For these records, the paired changes in deletion gap (archived minus matched clean) were +0.01146 in E1 and +0.01831 in E3. A loss in explanation similarity does not imply a decline on every fidelity measure. The ordinary-noise control is not matched for perturbation size. The comparison cannot isolate the effect of intent from the magnitude and distribution of changes.

E1 trains on CIC-IDS2017 and evaluates UNSW-NB15. E3 reverses the direction. There is one independent target cohort per direction. Seeds reuse these cohorts. The primary test averages repeated records within each flow and seed, then averages available seeds per flow. The sensitivity analysis additionally averages within the six-decimal feature groups to limit duplicate weighting.

The paired test uses signed ranks. Intervals describe the mean paired difference and are pointwise. The [analysis protocol](H5_PROTOCOL.md) defines the 16-test Holm family, 5,000 bootstrap resamples and the directional decision rule. A confidence interval and a signed-rank p-value can disagree because they target different summaries.

## Coverage and lineage

All 24 condition/run cells were measured. Each has 200 distinct original row IDs. The 18,000 pairs comprise 1,200 source identity comparisons, 1,200 noise controls, 1,200 source-neighbour matches and 14,400 archived comparisons. The 1,200 clean target references are shared by the three target conditions. The source identity control uses a separate population. No unmatched row was imputed or silently dropped. The [pair inventory](phase2/pair_inventory.csv) distinguishes repeated inputs, row IDs and unchanged attributions.

Each seed uses a single interventional TreeSHAP probability explainer (SHAP 0.51.0) for its frozen 200-tree forest, with the same 200 source training rows for both sides of every pair. Background identities are local to the parent model. The feature mapping is shared across all six. Identical transformed inputs reuse their attribution only within that explainer. The forest explanation does not describe the subsequent probability calibrator or inspection policy.

Each [run ledger](phase2/) identifies the comparison by the zero-based CSV record index in the pinned archive, excluding the header. Negative indices mark the controls. Scored-input hashes follow the archive’s float32 convention. The clean row ID, its feature group, both input and attribution digests, parent identities and paired metrics are retained. [Explainer lineage](phase1/explainer_lineage.json) records full fingerprints.

## Descriptive results

![SHAP metrics across controls and conditions](figures/shap_reliability_v3.png)

Unweighted means across three seeds per direction. Top-k columns are Jaccard indices.

| Direction | Condition | Cosine | Top 3 | Top 5 | Spearman | Consistency | Clean gap | Condition gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| E1 | Source identity | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.7587 | 0.0580 | 0.0580 |
| E1 | Ordinary noise | 0.9874 | 0.9413 | 0.9561 | 0.9714 | 0.9626 | 0.0133 | 0.0145 |
| E1 | Source neighbour | 0.6411 | 0.6935 | 0.8483 | 0.8406 | 0.9700 | 0.0133 | 0.0131 |
| E1 | Archived adversarial | 0.5647 | 0.5598 | 0.7902 | 0.6257 | 0.9810 | 0.0133 | 0.0247 |
| E3 | Source identity | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8165 | 0.0954 | 0.0954 |
| E3 | Ordinary noise | 0.9758 | 0.9465 | 0.9600 | 0.9673 | 0.7774 | 0.0460 | 0.0471 |
| E3 | Source neighbour | 0.7252 | 0.5677 | 0.8172 | 0.6655 | 0.8842 | 0.0460 | 0.1098 |
| E3 | Archived adversarial | 0.5568 | 0.5977 | 0.7931 | 0.4974 | 0.8976 | 0.0460 | 0.0648 |

The small-noise control uses 5% relative Gaussian noise with nonnegative clipping and integer packet counts. Rounding and zero values can leave some controls unchanged. The source-neighbour condition compares different observations and can reuse source examples. Clean source is an identity check and never serves as the target reference. With only six features, top-five sets share at least four features. Their minimum Jaccard is 4/6. The existing intersection-over-k measure is also saved under separate names.

Consistency uses five neighbours within each condition, excluding the observation itself. Repeated inputs and shared source matches can inflate this diagnostic. Deletion gap measures the extra absolute change in forest probability for the top three features versus three random features. Reference values and masks are identical within each pair. Masking related features can produce unrealistic combinations, so this is a model sensitivity measure.

## Secondary endpoints

| Direction | Comparison vs reference | Endpoint | Mean loss | 95% CI | Holm p |
|---|---|---|---:|---:|---:|
| E1 | Archived adversarial vs Ordinary noise | Top-3 Jaccard | 0.38170 | [0.36532, 0.39799] | 5.964e-92 |
| E1 | Archived adversarial vs Ordinary noise | Spearman correlation | 0.34568 | [0.33185, 0.35961] | 6.051e-98 |
| E1 | Archived adversarial vs Ordinary noise | Deletion gap | -0.01029 | [-0.01662, -0.00404] | 0.01745 |
| E1 | Archived adversarial vs Clean target | Deletion gap | -0.01146 | [-0.01741, -0.00513] | 0.004372 |
| E1 | Source neighbour vs Ordinary noise | Cosine similarity | 0.34677 | [0.30092, 0.39410] | 3.09e-45 |
| E1 | Source neighbour vs Ordinary noise | Top-3 Jaccard | 0.24799 | [0.21549, 0.28074] | 2.967e-35 |
| E1 | Source neighbour vs Ordinary noise | Spearman correlation | 0.13075 | [0.11218, 0.14951] | 3.89e-37 |
| E3 | Archived adversarial vs Ordinary noise | Top-3 Jaccard | 0.34849 | [0.33090, 0.36595] | 5.931e-91 |
| E3 | Archived adversarial vs Ordinary noise | Spearman correlation | 0.46990 | [0.45198, 0.48829] | 1.428e-97 |
| E3 | Archived adversarial vs Ordinary noise | Deletion gap | -0.01736 | [-0.02737, -0.00739] | 0.02138 |
| E3 | Archived adversarial vs Clean target | Deletion gap | -0.01831 | [-0.02850, -0.00812] | 0.02138 |
| E3 | Source neighbour vs Ordinary noise | Cosine similarity | 0.24929 | [0.22082, 0.28012] | 1.018e-78 |
| E3 | Source neighbour vs Ordinary noise | Top-3 Jaccard | 0.37860 | [0.35376, 0.40343] | 8.279e-73 |
| E3 | Source neighbour vs Ordinary noise | Spearman correlation | 0.30119 | [0.27563, 0.32733] | 1.139e-74 |

All losses equal reference minus comparison. The secondary endpoints do not determine H5. The [full signed-rank results](phase4/h5_statistical_results.csv) and [group sensitivity checks](phase4/h5_group_sensitivity.csv) include raw p-values and counts.

## Reproduction and scope

Run `python -B results/v3/gap5/paired_replay.py` from the project root. Use `--resume` to read completed ledgers and compute missing runs. Run `python -B results/v3/gap5/paired_analysis.py` to revalidate the saved pairs and rebuild summaries. See [24 run-level measurements](phase3/shap_reliability_v3.csv), [24 descriptive rows](phase3/shap_reliability_summary_v3.csv) and [file verification](manifests/protected_files_verification.json). Descriptive rows cover two directions, four conditions and three statistics (mean, sample SD, median).

The earlier [source-control audit](verified_conditions.csv) used different samples and remains separate. The central hypothesis table and prior releases were preserved. This local conclusion concerns explanation stability within the sampled cohorts. It does not establish classifier robustness or generalisation to an independent network.

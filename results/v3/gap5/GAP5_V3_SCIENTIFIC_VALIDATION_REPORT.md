# Gap 5 V3 SHAP reliability review

**H5 remains inconclusive.** All six valid-adversarial entries have zero pairs and no measurements. The available cross-benchmark comparison answers a separate exploratory question.

## Evidence

Run `python -B results/v3/gap5/shap_audit.py` from the repository root. The audit reuses the sealed TreeExplainer results from release `008e9af6-b9b5-4745-a274-8057f7c71147`. It verifies six parent digests, loads the real 200-tree bundles, and checks hashes of the three input tables. It does not recompute SHAP values.

[Condition inventory](verified_conditions.csv) includes 18 measured rows and six unmeasured rows. Each measured row has 2,000 pairs and 2,000 distinct original sample IDs. IDs are local to each condition and run. The 36,000 pairs do not represent 36,000 independent flows. Clean-source cosine of 1 compares each explanation with itself. This identity control cannot establish stability under change. Small-noise results are descriptive.

## Cross-benchmark comparison

Each difference is cross-benchmark minus clean source for the same fitted model. Two-sided exact Wilcoxon signed-rank tests use six run summaries each. Holm adjustment covers the three exploratory comparisons. [Full precision results](cross_benchmark_exploratory.csv) are available.

| Metric | Mean difference | Raw p | Adjusted p |
|---|---:|---:|---:|
| Stability cosine | -0.23021 | 0.03125 | 0.09375 |
| Top-five overlap | -0.07982 | 0.03125 | 0.09375 |
| Deletion fidelity gap | -0.02208 | 0.06250 | 0.09375 |

None met the 0.05 threshold after adjustment. There is one target cohort per direction. Reusing cohorts across seeds limits independence, so these nominal p-values cannot establish generalization. The cross-benchmark comparison also changes the data population. It cannot isolate a perturbation effect.

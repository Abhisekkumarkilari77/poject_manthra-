# Gap 3 V2 | Selective prediction

**Scientific status stays at the supplied 4/8.** The original H3 outcome is **inconclusive (insufficient pairs)**.
The six archived runs contain two previously evaluated target samples. There are no verified fresh cohorts for an independent test. This review completes 12 of the 13 requested tasks.

**The main finding is a trade-off.** At a requested 80%, source-only group weighting raised E3 mean target coverage from 31.58% to 56.74% and lowered E1 from 57.55% to 41.48%. Only 3/18 policies landed in the broad 70–90% band, compared with 4/18 previously. None reached the exact requested count.

Retrospective ranking reached all 18 counts. On E3 at 80%, QACS reduced error versus matched random acceptance by 2.89 percentage points while raising the accepted false-positive rate by about 1 point. **Only 0.41% of accepted attacks were detected.** Lower error alone would conceal this failure.

E1 is CIC-IDS2017 → UNSW-NB15. E3 reverses the direction. All reported means weight the three checkpoints equally. Seeds 11, 22 and 42 share target rows within a direction.

## 1. Source-only calibration

| Run | Rows | Eligible groups | Largest group | Max weight before | Max weight after | Attack share before | Attack share after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E1 / 11 | 19,857 | 11,236 | 972 | 4.90% | 0.0089% | 19.97% | 20.76% |
| E1 / 22 | 20,036 | 11,237 | 955 | 4.77% | 0.0089% | 19.88% | 20.59% |
| E1 / 42 | 20,363 | 11,237 | 864 | 4.24% | 0.0089% | 20.06% | 21.79% |
| E3 / 11 | 20,139 | 7,732 | 10,613 | 52.70% | 0.0129% | 73.42% | 49.19% |
| E3 / 22 | 17,150 | 7,732 | 4,765 | 27.78% | 0.0129% | 68.75% | 49.47% |
| E3 / 42 | 16,649 | 7,732 | 6,690 | 40.18% | 0.0129% | 67.31% | 49.14% |

An exact six-feature vector defines a group within a dataset. The source training, probability calibration, risk selection and final validation partitions share zero row indices and zero feature groups within each run. The selection procedure gives every eligible group the same total weight. The weight on each member is inversely proportional to its group size. Rows remain intact. The class shares above refer to effective calibration mass.

Only the risk cutoff changes. For each requested fraction, take the first score whose cumulative eligible group mass reaches it and include all ties. Hard-invalid and nonfinite scores are ineligible. This targets group mass, so accepted row shares can differ even on the source. The six locked policies precede target scoring. The final source partition measures coverage only. Model probabilities, classification thresholds, domain references and risk weights remain frozen.

The implementation defines U as predictive entropy, D as domain unfamiliarity and V as a constraint violation score. Eligible target rows all have V equal to zero. E3 seeds 11 and 42 also have a zero V coefficient. These samples cannot establish an independent benefit for V.

[Selection audit](group_selection_audit.csv) · [Per-run weights and cutoffs](calibration_results.csv) · [Source lock](manifests/freeze.json)

## 2. Deployment simulation

| Direction | Requested | Original target | V2 source holdout | V2 target | Target in band | V2 error | V2 FPR | V2 attack recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | 70.00% | 43.14% | 61.74% | 37.00% | 0/3 | 38.31% | 0.48% | 0.94% |
| E1 | 80.00% | 57.55% | 67.69% | 41.48% | 0/3 | 36.90% | 0.55% | 0.95% |
| E1 | 90.00% | 78.99% | 73.83% | 50.18% | 0/3 | 34.48% | 0.57% | 0.94% |
| E3 | 70.00% | 24.06% | 82.38% | 45.09% | 0/3 | 24.77% | 10.95% | 0.73% |
| E3 | 80.00% | 31.58% | 87.04% | 56.74% | 0/3 | 21.73% | 8.85% | 0.65% |
| E3 | 90.00% | 61.75% | 92.16% | 72.97% | 3/3 | 20.51% | 6.75% | 0.47% |

![Requested and observed coverage](figures/source_coverage.svg)

The original policy reached the 70–90% band in 0/6, 0/6 and 4/6 runs at the three requested levels. The revised counts are 0/6, 0/6 and 3/6. Hitting the band and reaching the exact requested count are distinct outcomes. The latter requires exactly floor(N × level) accepted rows.

### Original ungated RF reference at full coverage

| Direction | RF error | RF FPR | RF attack recall |
| --- | --- | --- | --- |
| E1 | 48.24% | 3.37% | 15.14% |
| E3 | 23.79% | 5.14% | 0.26% |

The RF reference uses the same frozen predicted labels and includes every target row. The archived H3 comparison requires lower accepted error and FPR against this reference under its coverage rule. Its registered paired Wilcoxon analysis and [saved outcome](../../tables/hypotheses_outcome.csv) are preserved.

## 3. Retrospective fixed-coverage diagnostic

| Direction | Level | Accepted | Inspect | Error | FPR | Attack recall | Macro-F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | 70% | 57,632 | 24,700 | 37.39% | 2.99% | 18.56% | 0.5234 |
| E1 | 80% | 65,865 | 16,467 | 41.87% | 3.15% | 16.84% | 0.4924 |
| E1 | 90% | 74,098 | 8,234 | 45.30% | 3.11% | 15.02% | 0.4646 |
| E3 | 70% | 140,000 | 60,000 | 20.69% | 6.94% | 0.48% | 0.4455 |
| E3 | 80% | 160,000 | 40,000 | 20.85% | 6.13% | 0.41% | 0.4447 |
| E3 | 90% | 180,000 | 20,000 | 21.34% | 5.52% | 0.34% | 0.4428 |

The selected counts are per seed. Each method orders the common eligible pool and takes floor(N × level) rows, with N including all rows. E1 has 82,332 eligible flows. E3 has 199,993 eligible flows out of 200,000. Seven hard-invalid flows always go to inspection in E3. An infeasible count stops analysis. No threshold is chosen from target labels.

Ranking uses increasing QACS risk, increasing one minus maximum calibrated class probability, or a reproducible pseudorandom permutation for each dataset and seed. Model predictions use the frozen decision threshold throughout. Ties use a separate label-free SHA-256 key on dataset and recorded row position, then the position itself. These IDs are unique within the archived cohort. Every order reproduced after input reversal. The random baseline is one locked draw per seed. [Expected random rates](diagnostics/target_cohorts.csv) are also available.

| Direction | Method | 80% error | 80% FPR | 80% attack recall | AURC | E-AURC |
| --- | --- | --- | --- | --- | --- | --- |
| E1 | confidence | 41.88% | 3.15% | 16.81% | 0.4162 | 0.2741 |
| E1 | qacs | 41.87% | 3.15% | 16.84% | 0.4253 | 0.2832 |
| E1 | random | 48.23% | 3.38% | 15.12% | 0.4830 | 0.3410 |
| E3 | confidence | 22.46% | 6.25% | 0.37% | 0.2879 | 0.2569 |
| E3 | qacs | 20.85% | 6.13% | 0.41% | 0.2764 | 0.2455 |
| E3 | random | 23.74% | 5.13% | 0.26% | 0.2376 | 0.2067 |

![Risk as coverage changes](figures/risk_coverage.svg)

AURC averages prefix error over every nonempty eligible rank. E-AURC subtracts the error area for an oracle placing all correct predictions first on the same pool. Each area describes a full ordering across coverage levels. The chart subsamples those curves for display. The deployment table above gives the coverage achievable with each frozen threshold.

Metrics use accepted rows. FPR divides false positives by accepted benign flows. Attack recall divides true positives by accepted attacks. Macro-F1 averages the two class F1 scores. Inspection rate equals one minus coverage. Missing denominators are undefined, including macro-F1 if a true class is absent.

[Fixed counts](fixed_coverage_results.csv) · [Matched methods](fixed_coverage/matched_baselines.csv) · [Confusion matrices](diagnostics/confusion_matrices.csv) · [Group size strata](diagnostics/group_performance.csv)

## 4. Exploratory V2 question

At identical retrospective counts, how do QACS error and accepted FPR compare with random and confidence-only acceptance? The table shows the 80% comparisons. Differences are QACS minus baseline in percentage points. Negative values favor QACS.

| Direction | Outcome | Baseline | Difference in pp | 95% CI in pp | Holm p |
| --- | --- | --- | --- | --- | --- |
| E1 | Error | random | -6.357 | [-11.404, -2.021] | 0.0880 |
| E1 | Error | confidence | -0.006 | [-2.257, +1.716] | 1.0000 |
| E1 | FPR | random | -0.234 | [-1.140, +0.383] | 1.0000 |
| E1 | FPR | confidence | -0.000 | [-0.041, +0.042] | 1.0000 |
| E3 | Error | random | -2.890 | [-3.317, -2.473] | 0.0120 |
| E3 | Error | confidence | -1.610 | [-1.888, -1.361] | 0.0120 |
| E3 | FPR | random | +0.998 | [+0.822, +1.177] | 0.0120 |
| E3 | FPR | confidence | -0.122 | [-0.198, -0.059] | 0.0260 |

Within each direction, 1,999 paired bootstrap draws resample whole target feature groups, using the same multiplicities for every method, coverage and model. Each draw recomputes seed-specific ratios, averages them and takes paired differences. Intervals are pointwise 95% percentile intervals. Two-sided centered bootstrap tail probabilities use a plus-one correction. Holm adjustment covers all 24 comparisons at alpha 0.05.

The masks stay fixed during resampling. Inference is conditional on these checkpoints, the chosen random masks and these observed cohorts. Equal feature values provide only a proxy for dependence. Sessions or hosts can share dependencies across groups. The bootstrap does not establish independence, simulate future shifts or count seeds as independent observations. At no level did both endpoints improve significantly against both comparators in both directions.

[All 24 exploratory comparisons](h3_statistical_results.csv) · [Independent evaluation requirements](statistical_tests/independent_h3.md)

## 5. Cross-dataset overlap check

The two datasets share some identical six-feature values. Equal values alone do not identify a shared physical flow. A separate sensitivity analysis excludes all target rows matching any source vector, keeps the locked deployment cutoffs and recomputes fixed prefixes on the remaining rows.

| Direction | Common vectors | Excluded rows | Remaining rows | V2 coverage | Fixed 80% error | Fixed 80% FPR | Fixed 80% attack recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | 285 | 35,781 | 46,551 | 68.17% | 36.55% | 0.58% | 0.98% |
| E3 | 352 | 15,468 | 184,532 | 54.05% | 20.22% | 6.19% | 0.36% |

The remaining rows have no exact source-vector matches. They still belong to the previously evaluated cohorts. They cannot serve as independent H3 evidence.

[Overlap by split](diagnostics/cross_dataset_overlap.csv) · [All disjoint-subset measurements](diagnostics/disjoint_feature_sensitivity.csv)

## 6. Audit and checklist

| Items | Outcome |
|---|---|
| 1–3 | Verified 138 run artifacts, measured group concentration and corrected selection mass |
| 4–5 | Recalibrated cutoffs exclusively on source selection and locked all six policies |
| 6–8 | Verified stable ranks, all six runs, 18 QACS counts and 36 matched controls |
| 9 | Recomputed all 96 confusion matrices and checked AURC and E-AURC using harmonic sums |
| 10 | **Pending** independent H3 evaluation on fresh cohorts |
| 11 | Verified source partition separation, label-free mask construction and original mask replay |
| 12 | Compared SHA-256 and size for 1,643 protected files including 1,433 existing models and results files. Zero changes |
| 13 | Generated this report and the supporting evidence |

13 unit tests passed. The output directory contains one compressed mask file per run, with flow positions, outcomes, scores, model identifiers and complete rankings. Exact per-group counts use the recorded TN, FP, FN, TP column order. The per-group CSV files list source group identifiers and both weight distributions.

[Audit summary](manifests/audit.json) · [Verified inputs](manifests/verified_inputs.csv) · [Test log](diagnostics/unit_tests.txt)

The analysis reused the six original 200-tree models. No fitting, archive extraction, ToN-IoT evaluation, Gap 4 or Gap 5 processing took place. The next scientific step is a prospectively locked evaluation on previously unused cohorts.

# Phase 3 Random Forest Stability Report

## Scope and safeguards

This run compares unweighted, balanced, and balanced-subsample Random Forests for CIC-IDS2017 and UNSW-NB15 in both transfer directions. All Phase 2 and initial Phase 3 outputs remain unchanged. Candidate and threshold selection use source data only. Target archives and labels are loaded only after both directions' source-only candidate selections are complete.

The target results are exploratory diagnostics: E1/E2 target data and metrics have already been examined in earlier runs, so these results are not a fresh blind test. CIC integrity is recorded as CRC-passed. UNSW integrity is recorded as a successful stream listing and matching manifest metadata, not a full CRC pass. Archives were not extracted or modified. ToN-IoT was not used because its manifest records truncated input.

The current model feature set is six legacy columns derived from three verified common inputs: flow duration, forward packets, and backward packets. The attached class-weight CSV is from a separate extended-feature experiment and is not an apples-to-apples result for this run.

Source partitions use 80% model training, 10% probability calibration, and 10% threshold validation. Exact duplicate-feature groups are kept in one partition. Thresholds maximize source-validation Macro-F1 subject to source-validation FPR at or below 5%; if no threshold satisfies the cap, the best attainable FPR/Macro-F1 trade-off is recorded and that candidate is ineligible for stable selection.

## Source-only candidate results

| Direction | Seed | Weight | Threshold | Val Macro-F1 | Attack recall | FPR | FNR | FPR cap met |
|---|---:|---|---:|---:|---:|---:|---:|---|
| E1 | 11 | unweighted | 0.64 | 0.8365 | 0.5855 | 0.0077 | 0.4145 | yes |
| E1 | 11 | balanced | 0.46 | 0.8574 | 0.7551 | 0.0497 | 0.2449 | yes |
| E1 | 11 | balanced_subsample | 0.50 | 0.8541 | 0.7158 | 0.0393 | 0.2842 | yes |
| E1 | 22 | unweighted | 0.50 | 0.8710 | 0.7059 | 0.0213 | 0.2941 | yes |
| E1 | 22 | balanced | 0.40 | 0.8729 | 0.7916 | 0.0493 | 0.2084 | yes |
| E1 | 22 | balanced_subsample | 0.46 | 0.8727 | 0.7881 | 0.0482 | 0.2119 | yes |
| E1 | 42 | unweighted | 0.50 | 0.8406 | 0.6427 | 0.0254 | 0.3573 | yes |
| E1 | 42 | balanced | 0.54 | 0.8333 | 0.5834 | 0.0095 | 0.4166 | yes |
| E1 | 42 | balanced_subsample | 0.60 | 0.8323 | 0.5802 | 0.0091 | 0.4198 | yes |
| E2 | 11 | unweighted | 0.95 | 0.3212 | 0.1157 | 0.0042 | 0.8843 | yes |
| E2 | 11 | balanced | 0.93 | 0.3293 | 0.1246 | 0.0053 | 0.8754 | yes |
| E2 | 11 | balanced_subsample | 0.95 | 0.3283 | 0.1236 | 0.0058 | 0.8764 | yes |
| E2 | 22 | unweighted | 0.91 | 0.8078 | 0.7666 | 0.0726 | 0.2334 | no |
| E2 | 22 | balanced | 0.92 | 0.8097 | 0.7700 | 0.0733 | 0.2300 | no |
| E2 | 22 | balanced_subsample | 0.90 | 0.8122 | 0.7739 | 0.0737 | 0.2261 | no |
| E2 | 42 | unweighted | 0.91 | 0.4205 | 0.1811 | 0.0034 | 0.8189 | yes |
| E2 | 42 | balanced | 0.90 | 0.4242 | 0.1854 | 0.0038 | 0.8146 | yes |
| E2 | 42 | balanced_subsample | 0.87 | 0.4271 | 0.1928 | 0.0170 | 0.8072 | yes |

### Across-seed summary

| Direction | Candidate | Mean Macro-F1 ± SD | Mean attack recall ± SD | Mean FPR ± SD | FPR cap met in every seed | Selected from source only |
|---|---|---:|---:|---:|---|---|
| E1 | unweighted | 0.8494 ± 0.0189 | 0.6447 ± 0.0602 | 0.0181 ± 0.0092 | yes | no |
| E1 | balanced | 0.8545 ± 0.0199 | 0.7100 ± 0.1112 | 0.0362 ± 0.0231 | yes | yes |
| E1 | balanced_subsample | 0.8531 ± 0.0202 | 0.6947 ± 0.1055 | 0.0322 ± 0.0205 | yes | no |

Source-only selected candidate for E1: `balanced`.
| E2 | unweighted | 0.5165 ± 0.2571 | 0.3545 ± 0.3584 | 0.0267 ± 0.0397 | no | no |
| E2 | balanced | 0.5211 ± 0.2544 | 0.3600 ± 0.3563 | 0.0275 ± 0.0397 | no | no |
| E2 | balanced_subsample | 0.5225 ± 0.2557 | 0.3634 ± 0.3572 | 0.0322 ± 0.0364 | no | no |

No candidate for E2 met the FPR cap in every seed; no candidate was advanced to target evaluation.

## Selected target results (exploratory)

| Direction | Seed | Selected weight | Accuracy | Macro-F1 | Weighted-F1 | Attack recall | FPR | FNR | ROC-AUC | PR-AUC |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E1 | 11 | balanced | 0.4777 | 0.3770 | 0.3517 | 0.0688 | 0.0214 | 0.9312 | 0.7017 | 0.7377 |
| E1 | 22 | balanced | 0.6127 | 0.5953 | 0.5868 | 0.3678 | 0.0871 | 0.6322 | 0.7055 | 0.7444 |
| E1 | 42 | balanced | 0.5005 | 0.4214 | 0.3997 | 0.1186 | 0.0316 | 0.8814 | 0.7033 | 0.7383 |

Target metrics are not used to rank, select, or tune these models. See `metrics/selected_target_phase2_comparison.csv` for explicitly exploratory differences from the frozen Phase 2 reference runs. Do not interpret these previously inspected target results as an independent confirmation.

## Comparison with frozen Phase 2 baselines

| Direction | Seed | Phase 2 Macro-F1 | Exploratory target Macro-F1 | Delta Macro-F1 | Phase 2 attack recall | Target attack recall | Phase 2 FPR | Target FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E1 | 11 | 0.4217 | 0.3770 | -0.0446 | 0.1191 | 0.0688 | 0.0319 | 0.0214 |
| E1 | 22 | 0.4217 | 0.5953 | +0.1736 | 0.1191 | 0.3678 | 0.0319 | 0.0871 |
| E1 | 42 | 0.4217 | 0.4214 | -0.0003 | 0.1191 | 0.1186 | 0.0319 | 0.0316 |

Target performance varied substantially across seeds; the apparent gain for seed 22 came with higher FPR and does not establish a stable transfer improvement. E2 was not evaluated on target because no candidate satisfied the source FPR cap in every seed.

## Grouping and limitations

Duplicate-feature groups were isolated across train, calibration, and threshold validation. `dataset_inventory/group_split_diagnostics.csv` checks whether a capture/archive-member holdout was feasible. A one-member UNSW source file cannot support archive-member holdout. This run does not include Extra Trees, boosting, hyperparameter search, resampling, or feature ablations; those should be considered only after these source-only stability results are reviewed.

## Reproducibility

- Seeds: 11, 22, 42.
- Command: `python -B scripts\run_phase3_stability.py --experiments E1 E2 --seeds 11 22 42`.
- Outputs: `D:\final_year_sample\results\phase3\stability\20261126T090219424004Z`.
- Every candidate has a saved model bundle (preprocessor, classifier, calibrator, and threshold), configuration, source predictions, threshold sweep, and leakage audit. Selected candidates also have target predictions and target-evaluation audits.

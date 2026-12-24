# Phase 3 Extra Trees and HistGradientBoosting Comparison

## Protocol

This is a controlled comparison with the frozen multi-seed Random Forest source-validation results. It reuses the saved source sample order and exact train/calibration/threshold-validation split manifests for seeds 11, 22, and 42. The preprocessor is fit on source training data only, probability calibration is fit on the separate source calibration partition, and thresholds are selected on source threshold-validation data only.

The primary threshold objective remains source Macro-F1 subject to FPR <= 5%. Stable candidates must meet that cap for every seed. Accuracy is recorded at the primary threshold, and an additional source-only accuracy-maximizing threshold under the same FPR cap is reported as a diagnostic; it does not replace the predeclared Macro-F1 selection rule.

Target scores are exploratory diagnostics only because E1/E2 target data were examined in earlier runs. They were loaded only after all source selections and were not used to select models or thresholds. No accuracy improvement is claimed unless it is measured, repeatable on source validation, and meets the FPR rule.

The attached `class_weight_comparison_seed11.csv` is not used as a comparator: it does not include the feature order, experiment direction, or split manifest needed to establish an apples-to-apples comparison with the frozen six-column runs.

- Calibration: `isotonic`.
- Seeds: `11, 22, 42`.
- Exact command: `C:\Users\abhis\AppData\Local\Programs\Python\Python311\python.exe -B scripts\run_phase3_tree_comparison.py --seeds 11 22 42`.
- Output directory: `results\phase3\tree_comparison\20261126T095029647561Z`.

## Source validation stability

| Direction | Model candidate | Mean accuracy at Macro-F1 threshold ± SD | Mean accuracy at accuracy-optimal threshold | Mean Macro-F1 ± SD | Mean attack recall | Mean FPR | FPR cap met in every seed |
|---|---|---:|---:|---:|---:|---:|---|
| E1 | ExtraTrees_balanced | 0.8834 ± 0.0215 | 0.8834 | 0.7745 ± 0.0821 | 0.5258 | 0.0303 | yes |
| E1 | ExtraTrees_unweighted | 0.8850 ± 0.0206 | 0.8854 | 0.7726 ± 0.0771 | 0.4991 | 0.0218 | yes |
| E1 | HistGradientBoosting_balanced | 0.9147 ± 0.0112 | 0.9165 | 0.8505 ± 0.0265 | 0.6743 | 0.0274 | yes |
| E1 | HistGradientBoosting_unweighted | 0.9168 ± 0.0083 | 0.9170 | 0.8549 ± 0.0244 | 0.6844 | 0.0270 | yes |
| E1 | RandomForest_balanced | 0.9145 ± 0.0038 | 0.9168 | 0.8545 ± 0.0199 | 0.7100 | 0.0362 | yes |
| E1 | RandomForest_balanced_subsample | 0.9147 ± 0.0038 | 0.9163 | 0.8531 ± 0.0202 | 0.6947 | 0.0322 | yes |
| E1 | RandomForest_unweighted | 0.9162 ± 0.0070 | 0.9168 | 0.8494 ± 0.0189 | 0.6447 | 0.0181 | yes |
| E2 | ExtraTrees_balanced | 0.8066 ± 0.0396 | not met in every seed | 0.7936 ± 0.0304 | 0.7477 | 0.0601 | no |
| E2 | ExtraTrees_unweighted | 0.8004 ± 0.0382 | not met in every seed | 0.7874 ± 0.0290 | 0.7391 | 0.0608 | no |
| E2 | HistGradientBoosting_balanced | 0.6529 ± 0.2736 | not met in every seed | 0.6405 ± 0.2803 | 0.5364 | 0.0395 | no |
| E2 | HistGradientBoosting_unweighted | 0.6552 ± 0.2755 | not met in every seed | 0.6426 ± 0.2821 | 0.5399 | 0.0400 | no |
| E2 | RandomForest_balanced | 0.5375 ± 0.2495 | not met in every seed | 0.5211 ± 0.2544 | 0.3600 | 0.0275 | no |
| E2 | RandomForest_balanced_subsample | 0.5383 ± 0.2512 | not met in every seed | 0.5225 ± 0.2557 | 0.3634 | 0.0322 | no |
| E2 | RandomForest_unweighted | 0.5338 ± 0.2513 | not met in every seed | 0.5165 ± 0.2571 | 0.3545 | 0.0267 | no |

## Source-only selections

- **E1**: Extra Trees = `ExtraTrees_balanced`; HistGradientBoosting = `HistGradientBoosting_unweighted`; best eligible overall = `HistGradientBoosting_unweighted`.
  Supplemental source-only accuracy leader under the same FPR cap: `HistGradientBoosting_unweighted` (mean accuracy 0.9170).
- **E2**: Extra Trees = `none met the cap`; HistGradientBoosting = `none met the cap`; best eligible overall = `none`.

## Selected target results (exploratory)

| Direction | Model candidate | Seed | Accuracy | Macro-F1 | Weighted-F1 | Attack recall | FPR | FNR | Inference ms/sample |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E1 | ExtraTrees_balanced | 11 | 0.5182 | 0.4668 | 0.4501 | 0.1887 | 0.0781 | 0.8113 | 0.02233 |
| E1 | ExtraTrees_balanced | 22 | 0.6199 | 0.6049 | 0.5971 | 0.3857 | 0.0930 | 0.6143 | 0.02403 |
| E1 | ExtraTrees_balanced | 42 | 0.4494 | 0.3101 | 0.2787 | 0.0000 | 0.0000 | 1.0000 | 0.02258 |
| E1 | HistGradientBoosting_unweighted | 11 | 0.4674 | 0.3727 | 0.3480 | 0.0715 | 0.0475 | 0.9285 | 0.01316 |
| E1 | HistGradientBoosting_unweighted | 22 | 0.6333 | 0.6240 | 0.6181 | 0.4327 | 0.1211 | 0.5673 | 0.00852 |
| E1 | HistGradientBoosting_unweighted | 42 | 0.5398 | 0.4958 | 0.4807 | 0.2218 | 0.0706 | 0.7782 | 0.00832 |

Frozen Random Forest target results are shown for context only:

| Direction | RF candidate | Seed | Accuracy | Macro-F1 | Attack recall | FPR |
|---|---|---:|---:|---:|---:|---:|
| E1 | balanced | 11 | 0.4777 | 0.3770 | 0.0688 | 0.0214 |
| E1 | balanced | 22 | 0.6127 | 0.5953 | 0.3678 | 0.0871 |
| E1 | balanced | 42 | 0.5005 | 0.4214 | 0.1186 | 0.0316 |

## Reproducibility and limits

Candidate configurations, source predictions, threshold sweeps, model bundles, split checks, per-class results, confusion matrices, and leakage audits are saved under this run directory. Extra Trees uses the frozen direction-specific Random Forest tree count, depth, leaf size, and feature-subsampling settings; HistGradientBoosting uses the predeclared 200-iteration, 31-leaf configuration. These are controlled comparisons, not an exhaustive hyperparameter search. No dataset archive was extracted or modified. Do not use the already-inspected target results as independent validation.

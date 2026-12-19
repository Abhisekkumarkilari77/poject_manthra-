## Gap 4 · Same-domain measurement robustness

Across the nine runs, mean macro-F1 was **0.6461** on clean data and **0.6152** at 10% duration noise. The lowest mean was **0.5699** under R7. At 10% noise, 3.19% of predictions and 3.13% of inspection decisions changed. These averages give equal weight to each run.

### 4.1 Objective
Measure how recording errors affect classification, inspection decisions and risk among accepted flows.

### 4.2 Hypothesis
At equal coverage, does QACS reduce selective risk relative to other ranking methods? This supplementary analysis addresses data quality. It does not measure adversarial robustness.

### 4.3 Experimental configuration
Nine frozen forests cover three datasets and three seeds. Each of eight conditions uses the full holdout for that run, giving **468,811 flow evaluations per condition** and **3,750,488 overall**. Repeated observations are included. The 200-flow samples in Gaps 5 and 6 are separate.

### 4.4 Dataset and model verification
All nine forest hashes matched the manifest. Model directory hashes were unchanged after evaluation. The first table includes historical leakage flags. The second independently counts distinct six-feature combinations shared between partitions. UNSW uses a separate test file with overlapping measurements. Such matches do not establish flow identity.

### 4.5 Clean baseline
The first table replays the archived Gap 1 models on their original final-validation partitions. All nine runs reproduced accuracy, macro-F1, attack recall and false-positive rate within 1e-10.

The second table gives the R0 reference for this study. Gaps 2-4 use E1 for CIC and E3 for UNSW, whereas Gap 1 used E2 and E4. CIC thresholds differ. UNSW here uses the separate 82,332-row test file instead of the smaller source holdout. TON uses E5 in both cases, with small numeric differences between the fast scoring path and the saved preprocessing pipeline. Compare R1-R7 only against R0, never against the archived scores.

Delta columns subtract the archived Gap 1 measurements. The maximum absolute difference across accuracy, macro-F1, recall and false-positive rate was 0.1767321. Coverage and selective risk use the frozen gate here. Average precision summarizes the precision-recall curve.

### 4.6 Recording conditions
| ID | Change to recorded fields |
|---|---|
| R0 | Original values |
| R1–R3 | Duration multiplied by one plus a uniform offset bounded by ±1%, ±5% or ±10%, using the same draws across levels |
| R4 | Randomly remove 5% of durations and apply the frozen training imputer |
| R5 | Round packet rate to two decimal places |
| R6 | Round duration to the nearest millisecond |
| R7 | Apply 5% duration noise, both rounding rules and the R4 missingness mask |

Only the specified fields change. Derived fields remain as recorded. The quality table counts missing cells before imputation and rows changed relative to clean data.

### 4.7 Dataset means and sample standard deviations

### 4.8 Measurements for every seed

### 4.9 Degradation
Drops subtract each condition from clean performance. Risk increase reverses that subtraction. Change rates count disagreements with the same clean rows.

### 4.10 Defensive method comparison
RF evaluates all rows. Five selective methods accept the lowest scores at each target coverage, breaking ties in original row order. The logistic model learns to predict errors on the validation partition only. A single validation class triggers a QACS fallback. Runs with fallback count as repeated QACS scores, not independent logistic evidence.

Accepted recall and false-positive rate use accepted positives and accepted negatives respectively. A dash marks an undefined value. Confidence and binary entropy often induce identical rankings.

### 4.11 Risk and coverage
The next table includes all seed-level comparisons. AURC integrates the full ranked curve and repeats across coverage targets. Figures 4.6 and 4.8 average R1–R7. Figure 4.9 uses the frozen gate.

### 4.12 Statistical tests
Each dataset contributes one paired difference after averaging seeds and R1–R7. Positive percentage points favor QACS. One-sided Wilcoxon signed-rank tests use Holm correction across 12 comparisons. With three datasets, even three positive nonzero differences give a minimum exact one-sided p-value of 0.125. These tests cannot establish significance at 0.05.

### 4.13 Confidence intervals
Percentile intervals use 10,000 bootstrap resamples of the three paired seed measurements within each dataset. These descriptive bounds capture limited seed variation and cannot quantify generalization to new datasets.

### 4.14 Reading the figures
Figures 4.1–4.5 isolate duration noise. Figure 4.7 includes all conditions. Positive losses indicate worse performance. Overlapping lines can hide methods with identical ranks.

### 4.15 Key findings
Across the nine runs, mean macro-F1 was **0.6461** on clean data and **0.6152** at 10% duration noise. The lowest mean was **0.5699** under R7. At 10% noise, 3.19% of predictions and 3.13% of inspection decisions changed. These averages give equal weight to each run.

### 4.16 Limitations
UNSW shares feature combinations across files. Seed repetitions share observations. Uniform recording noise models only one error distribution. Logistic fallback occurred in 0 of nine runs. Earlier sampled results are retained below for comparison.

### 4.17 Conclusion
At 80% coverage across R1-R7, QACS selective risk exceeded confidence ranking by 2.53 percentage points and logistic fusion by 2.79 points. It was 0.83 points lower than distance alone. No comparison established a statistically significant QACS advantage after correction.

#### Earlier 200-flow pilot per seed
This smaller sample is separate from the full-holdout analysis.

## Condition means

| condition | accuracy | precision | attack_recall | macro_f1 | fpr | fnr | roc_auc | average_precision | coverage | selective_risk | inspection_rate | prediction_change | gate_change |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R0 | 0.7382 | 0.95272 | 0.5271 | 0.64609 | 0.01672 | 0.4729 | 0.93983 | 0.90768 | 0.78949 | 0.20406 | 0.21051 | 0.0 | 0.0 |
| R1 | 0.73409 | 0.93682 | 0.52908 | 0.64048 | 0.02044 | 0.47092 | 0.93973 | 0.90668 | 0.78728 | 0.20552 | 0.21272 | 0.00862 | 0.00955 |
| R2 | 0.72732 | 0.93646 | 0.51493 | 0.63075 | 0.01866 | 0.48507 | 0.93991 | 0.90353 | 0.77921 | 0.21058 | 0.22079 | 0.01756 | 0.02053 |
| R3 | 0.71583 | 0.93768 | 0.48914 | 0.61523 | 0.01611 | 0.51086 | 0.93996 | 0.89981 | 0.77127 | 0.22 | 0.22873 | 0.03187 | 0.03128 |
| R4 | 0.72798 | 0.95265 | 0.50721 | 0.63334 | 0.0161 | 0.49279 | 0.93631 | 0.90181 | 0.78263 | 0.21106 | 0.21737 | 0.01088 | 0.0079 |
| R5 | 0.73813 | 0.95261 | 0.52687 | 0.64598 | 0.01674 | 0.47313 | 0.93978 | 0.90754 | 0.78927 | 0.20408 | 0.21073 | 0.00013 | 0.00049 |
| R6 | 0.67017 | 0.97767 | 0.41989 | 0.58406 | 0.00681 | 0.58011 | 0.93293 | 0.89624 | 0.73269 | 0.21014 | 0.26731 | 0.07818 | 0.0581 |
| R7 | 0.66065 | 0.97665 | 0.39741 | 0.56986 | 0.00629 | 0.60259 | 0.93016 | 0.88784 | 0.71973 | 0.2137 | 0.28027 | 0.09007 | 0.07777 |

## Gap 1 reproduction

| dataset | seed | model | rows | threshold | accuracy | macro_f1 | attack_recall | fpr | max_abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WITHIN_CIC | 11 | E2 | 40157 | 0.42 | 0.925642 | 0.870872 | 0.700891 | 0.019661 | 0.0 |
| WITHIN_CIC | 22 | E2 | 40891 | 0.47 | 0.914749 | 0.854453 | 0.697496 | 0.032844 | 0.0 |
| WITHIN_CIC | 42 | E2 | 40194 | 0.56 | 0.92678 | 0.875843 | 0.726022 | 0.023923 | 0.0 |
| WITHIN_UNSW | 11 | E4 | 33872 | 0.97 | 0.475112 | 0.423454 | 0.143588 | 0.001751 | 0.0 |
| WITHIN_UNSW | 22 | E4 | 34546 | 0.97 | 0.389452 | 0.353971 | 0.112786 | 0.001668 | 0.0 |
| WITHIN_UNSW | 42 | E4 | 36166 | 0.95 | 0.394929 | 0.369296 | 0.137953 | 0.003418 | 0.0 |
| WITHIN_TON | 11 | E5 | 34131 | 0.99 | 0.680232 | 0.52002 | 0.663186 | 0.00625 | 0.0 |
| WITHIN_TON | 22 | E5 | 33282 | 0.97 | 0.950153 | 0.819062 | 0.94993 | 0.045771 | 0.0 |
| WITHIN_TON | 42 | E5 | 33160 | 0.993 | 0.646592 | 0.497719 | 0.627726 | 0.0047 | 0.0 |

## Shared feature combinations

| dataset | seed | separate_test_file | train_cal | train_val | train_test | cal_val | cal_test | val_test |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WITHIN_CIC | 11 | False | 0 | 0 | 0 | 0 | 0 | 0 |
| WITHIN_CIC | 22 | False | 0 | 0 | 0 | 0 | 0 | 0 |
| WITHIN_CIC | 42 | False | 0 | 0 | 0 | 0 | 0 | 0 |
| WITHIN_TON | 11 | False | 0 | 0 | 0 | 0 | 0 | 0 |
| WITHIN_TON | 22 | False | 0 | 0 | 0 | 0 | 0 | 0 |
| WITHIN_TON | 42 | False | 0 | 0 | 0 | 0 | 0 | 0 |
| WITHIN_UNSW | 11 | True | 0 | 0 | 1023 | 0 | 193 | 168 |
| WITHIN_UNSW | 22 | True | 0 | 0 | 1030 | 0 | 191 | 169 |
| WITHIN_UNSW | 42 | True | 0 | 0 | 1050 | 0 | 183 | 170 |

## Paired comparisons

| target | reference | n | mean_reduction_pp | wins | W | p | p_holm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.7 | Confidence | 3 | -4.37566 | 1 | 2.0 | 0.75 | 1.0 |
| 0.7 | Distance | 3 | 2.00975 | 1 | 3.0 | 0.625 | 1.0 |
| 0.7 | Logistic | 3 | -4.89699 | 0 | 0.0 | 1.0 | 1.0 |
| 0.7 | Uncertainty | 3 | -4.37566 | 1 | 2.0 | 0.75 | 1.0 |
| 0.8 | Confidence | 3 | -2.53088 | 1 | 2.0 | 0.75 | 1.0 |
| 0.8 | Distance | 3 | 0.83114 | 1 | 3.0 | 0.625 | 1.0 |
| 0.8 | Logistic | 3 | -2.78678 | 1 | 1.0 | 0.875 | 1.0 |
| 0.8 | Uncertainty | 3 | -2.53088 | 1 | 2.0 | 0.75 | 1.0 |
| 0.9 | Confidence | 3 | -1.05109 | 1 | 1.0 | 0.875 | 1.0 |
| 0.9 | Distance | 3 | 0.37724 | 2 | 4.0 | 0.375 | 1.0 |
| 0.9 | Logistic | 3 | -1.12712 | 1 | 1.0 | 0.875 | 1.0 |
| 0.9 | Uncertainty | 3 | -1.05113 | 1 | 1.0 | 0.875 | 1.0 |

![Figure 4.1](../figures/within_gap4_01.png)

![Figure 4.2](../figures/within_gap4_02.png)

![Figure 4.3](../figures/within_gap4_03.png)

![Figure 4.4](../figures/within_gap4_04.png)

![Figure 4.5](../figures/within_gap4_05.png)

![Figure 4.6](../figures/within_gap4_06.png)

![Figure 4.7](../figures/within_gap4_07.png)

![Figure 4.8](../figures/within_gap4_08.png)

![Figure 4.9](../figures/within_gap4_09.png)

![Figure 4.10](../figures/within_gap4_10.png)
# G5 and G6 on a new network: result

Run on 27 December 2026, once, under rules approved before any code was written ([protocol.yaml](../../research/g5_g6_v2/protocol.yaml)).

## Result

**Neither gap is fully filled.** Every one of the 24 cases had to pass.

| Gap | Claim tested | Passed | Needed | Result |
|---|---|---|---|---|
| G5 | With 1,000 labelled flows of a new network, a small error checker using entropy and SHAP signals finds wrong decisions | 14 of 24 | 24 | Not met |
| G6 | With the same labels, explaining only the riskiest 40% of flows halves the time and still explains 80% of wrong decisions | 16 of 24 | 24 | Not met |

The earlier narrower within-dataset claims of G5 and G6 are unchanged. The original G5 claim, that SHAP strength alone reveals errors, stays unfilled.

## What was run

- **Cases:** 2 directions (CIC-IDS2017 to UNSW-NB15 and back), 6 seeds and 2 detectors (LightGBM and a neural network).
- **Labels used from the new network:** 1,000 flows, of which 500 adapt the detector and 500 train the error checker.
- **Judged on:** 20,000 other flows per case for G5, and 2,000 of them for G6.
- **Evidence level:** development only. These flows were used in earlier studies, so even a pass would not have filled a gap without a test on a new dataset. The final test labels stayed closed.

## G5: finding wrong decisions

| Mark | Limit | Cases that met it |
|---|---|---|
| AUROC | at least 0.80 | 21 of 24 |
| Wrong decisions flagged | at least 0.80 | 18 of 24 |
| Correct decisions flagged | at most 0.20 | 19 of 24 |
| All three together | | 14 of 24 |

CIC to UNSW passed 9 of 12 cases and UNSW to CIC passed 5 of 12.

**SHAP cannot be credited.** The rule needed a clear gain in every case.

- Compared with the same checker without SHAP, SHAP clearly helped in 7 cases, clearly hurt in 4 and made no clear difference in 13.
- Entropy alone had a higher AUROC than the SHAP checker in 20 of 24 cases (mean 0.916 against 0.889). This comparison uses single values, without intervals.
- Entropy alone was not a separate test with its own marks, so it does not count as a pass.

| Direction | Seed | Detector | Wrong decisions | AUROC | Wrong flagged | Correct flagged | AUROC, no SHAP | AUROC, entropy | SHAP gain, 95% interval | Passed |
|---|---|---|---|---|---|---|---|---|---|---|
| CIC to UNSW | 11 | lightgbm | 1850 | 0.925 | 0.890 | 0.033 | 0.958 | 0.965 | -0.079 to -0.016 | Yes |
| CIC to UNSW | 11 | network | 970 | 0.934 | 0.767 | 0.042 | 0.891 | 0.958 | +0.022 to +0.079 | No |
| UNSW to CIC | 11 | lightgbm | 1611 | 0.891 | 0.899 | 0.199 | 0.898 | 0.884 | -0.055 to +0.021 | Yes |
| UNSW to CIC | 11 | network | 2063 | 0.916 | 0.955 | 0.248 | 0.855 | 0.928 | -0.008 to +0.120 | No |
| CIC to UNSW | 22 | lightgbm | 726 | 0.903 | 0.923 | 0.188 | 0.881 | 0.933 | +0.012 to +0.035 | Yes |
| CIC to UNSW | 22 | network | 1000 | 0.873 | 0.801 | 0.124 | 0.910 | 0.957 | -0.089 to -0.014 | Yes |
| UNSW to CIC | 22 | lightgbm | 1862 | 0.893 | 0.863 | 0.112 | 0.901 | 0.932 | -0.027 to +0.003 | Yes |
| UNSW to CIC | 22 | network | 2193 | 0.932 | 0.819 | 0.064 | 0.891 | 0.929 | +0.011 to +0.108 | Yes |
| CIC to UNSW | 42 | lightgbm | 1925 | 0.965 | 0.975 | 0.167 | 0.967 | 0.973 | -0.005 to +0.005 | Yes |
| CIC to UNSW | 42 | network | 1637 | 0.954 | 0.836 | 0.026 | 0.962 | 0.974 | -0.018 to -0.005 | Yes |
| UNSW to CIC | 42 | lightgbm | 1231 | 0.650 | 0.412 | 0.138 | 0.653 | 0.679 | -0.099 to +0.047 | No |
| UNSW to CIC | 42 | network | 1989 | 0.874 | 0.945 | 0.195 | 0.884 | 0.909 | -0.067 to +0.040 | Yes |
| CIC to UNSW | 101 | lightgbm | 1615 | 0.935 | 0.929 | 0.151 | 0.932 | 0.962 | -0.004 to +0.010 | Yes |
| CIC to UNSW | 101 | network | 979 | 0.948 | 0.395 | 0.014 | 0.928 | 0.964 | +0.011 to +0.032 | No |
| UNSW to CIC | 101 | lightgbm | 1507 | 0.824 | 0.845 | 0.222 | 0.724 | 0.829 | -0.069 to +0.226 | No |
| UNSW to CIC | 101 | network | 1945 | 0.857 | 0.895 | 0.218 | 0.858 | 0.880 | -0.103 to +0.109 | No |
| CIC to UNSW | 202 | lightgbm | 3254 | 0.982 | 0.976 | 0.043 | 0.979 | 0.963 | -0.002 to +0.008 | Yes |
| CIC to UNSW | 202 | network | 1334 | 0.961 | 0.972 | 0.254 | 0.914 | 0.964 | +0.028 to +0.090 | No |
| UNSW to CIC | 202 | lightgbm | 1156 | 0.732 | 0.657 | 0.221 | 0.721 | 0.785 | -0.089 to +0.058 | No |
| UNSW to CIC | 202 | network | 2745 | 0.956 | 0.948 | 0.095 | 0.888 | 0.924 | +0.013 to +0.105 | Yes |
| CIC to UNSW | 303 | lightgbm | 1587 | 0.937 | 0.951 | 0.107 | 0.931 | 0.955 | -0.010 to +0.026 | Yes |
| CIC to UNSW | 303 | network | 890 | 0.943 | 0.861 | 0.067 | 0.936 | 0.969 | -0.017 to +0.032 | Yes |
| UNSW to CIC | 303 | lightgbm | 1314 | 0.719 | 0.526 | 0.131 | 0.867 | 0.858 | -0.359 to -0.054 | No |
| UNSW to CIC | 303 | network | 1650 | 0.829 | 0.480 | 0.169 | 0.747 | 0.915 | +0.002 to +0.151 | No |

## G6: explaining fewer flows

| Mark | Limit | Cases that met it |
|---|---|---|
| Wrong decisions explained | at least 0.80 | 22 of 24 |
| Time saved, slowest of 5 repeats | at least 0.50 | 17 of 24 |
| Both, on a quiet computer | | 16 of 24 |

- The risk ranking explained 92.0% of wrong decisions on average, against 40.4% for a random 40% of flows and 93.4% for entropy alone.
- All 7 time misses saved between 43.2% and 49.95%. In 2 of them, other programs were still using too much of the computer after three tries.
- The middle repeat saved at least 55% in every case. This is shown for information only. The rules count the slowest repeat, and that was not changed after seeing the results.
- G6 uses the checker without SHAP signals to choose the flows.

| Direction | Seed | Detector | Wrong decisions | Errors explained | By entropy | By chance | Time saved, slowest | Time saved, middle | Quiet | Passed |
|---|---|---|---|---|---|---|---|---|---|---|
| CIC to UNSW | 11 | lightgbm | 177 | 0.994 | 0.994 | 0.407 | 0.5778 | 0.588 | Yes | Yes |
| CIC to UNSW | 11 | network | 92 | 0.967 | 0.967 | 0.348 | 0.5621 | 0.566 | Yes | Yes |
| UNSW to CIC | 11 | lightgbm | 157 | 0.987 | 0.975 | 0.471 | 0.5874 | 0.590 | Yes | Yes |
| UNSW to CIC | 11 | network | 205 | 0.961 | 0.951 | 0.488 | 0.4995 | 0.574 | Yes | No |
| CIC to UNSW | 22 | lightgbm | 84 | 0.976 | 0.976 | 0.500 | 0.4320 | 0.573 | Yes | No |
| CIC to UNSW | 22 | network | 114 | 1.000 | 1.000 | 0.465 | 0.5715 | 0.577 | Yes | Yes |
| UNSW to CIC | 22 | lightgbm | 198 | 0.944 | 0.949 | 0.369 | 0.5523 | 0.565 | Yes | Yes |
| UNSW to CIC | 22 | network | 208 | 0.885 | 0.918 | 0.380 | 0.4929 | 0.555 | Yes | No |
| CIC to UNSW | 42 | lightgbm | 168 | 0.994 | 1.000 | 0.435 | 0.5505 | 0.567 | Yes | Yes |
| CIC to UNSW | 42 | network | 152 | 0.993 | 0.993 | 0.480 | 0.5665 | 0.587 | Yes | Yes |
| UNSW to CIC | 42 | lightgbm | 120 | 0.467 | 0.508 | 0.358 | 0.4777 | 0.591 | No | No |
| UNSW to CIC | 42 | network | 202 | 0.960 | 0.931 | 0.381 | 0.4644 | 0.579 | Yes | No |
| CIC to UNSW | 101 | lightgbm | 154 | 1.000 | 1.000 | 0.390 | 0.5502 | 0.564 | Yes | Yes |
| CIC to UNSW | 101 | network | 94 | 1.000 | 1.000 | 0.404 | 0.4948 | 0.553 | Yes | No |
| UNSW to CIC | 101 | lightgbm | 154 | 0.805 | 0.786 | 0.344 | 0.5904 | 0.618 | Yes | Yes |
| UNSW to CIC | 101 | network | 192 | 0.854 | 0.891 | 0.339 | 0.5736 | 0.610 | Yes | Yes |
| CIC to UNSW | 202 | lightgbm | 328 | 0.997 | 0.994 | 0.351 | 0.5401 | 0.597 | Yes | Yes |
| CIC to UNSW | 202 | network | 122 | 0.885 | 0.992 | 0.311 | 0.4782 | 0.565 | No | No |
| UNSW to CIC | 202 | lightgbm | 119 | 0.731 | 0.832 | 0.420 | 0.6007 | 0.606 | Yes | No |
| UNSW to CIC | 202 | network | 274 | 0.821 | 0.964 | 0.409 | 0.5878 | 0.609 | Yes | Yes |
| CIC to UNSW | 303 | lightgbm | 156 | 1.000 | 1.000 | 0.423 | 0.5553 | 0.563 | Yes | Yes |
| CIC to UNSW | 303 | network | 87 | 1.000 | 1.000 | 0.437 | 0.5606 | 0.576 | Yes | Yes |
| UNSW to CIC | 303 | lightgbm | 118 | 0.932 | 0.856 | 0.390 | 0.5946 | 0.601 | Yes | Yes |
| UNSW to CIC | 303 | network | 146 | 0.925 | 0.932 | 0.390 | 0.5668 | 0.589 | Yes | Yes |

## The adapted detector

Means over 12 cases per direction. "Before" is the detector without the 500 adaptation labels.

| Direction | Macro-F1 before | Macro-F1 after | Recall after | False alarms after |
|---|---|---|---|---|
| CIC to UNSW | 0.492 | 0.696 | 0.690 | 0.065 |
| UNSW to CIC | 0.547 | 0.851 | 0.787 | 0.063 |

## Without near-copy flows

Evaluation flows that equal a labelled or source training flow in everything but duration were removed.

- **G5:** still 14 of 24 cases meet all three marks.
- **G6:** cases that explain at least 80% of wrong decisions fall from 22 to 20.

## Limits of this study

- The 40% budget for G6 was chosen after reading earlier results on these datasets.
- The checker learned from few examples: between 15 and 70 wrong decisions per case.
- G6 timing used 20 SHAP orders per flow, while the G5 signals used 200. The time saving is therefore measured at the cheaper setting.
- Two settings were fixed during the trial run, before the real run: the check for other programs wrongly counted idle time, and G6 with 200 orders would have taken hours.
- Timing comes from one computer.
- The study measured whether SHAP helped. It did not test why it did or did not.

## What happens next

Under the approved rules there is no second version on these flows, and the test on a new dataset is not opened.

## Files

- [g5_runs.csv](g5_runs.csv) and [g6_runs.csv](g6_runs.csv): every case, with more columns
- [g5g6.py](../../research/g5_g6_v2/g5g6.py): the program; its hash is in [code.sha256](code.sha256)

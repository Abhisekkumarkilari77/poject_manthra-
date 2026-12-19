# Classifier comparison

E1 and E2 train on CIC and test on UNSW and ToN. E3 and E4 train on UNSW and test on CIC and ToN. E5 and E6 train on ToN and test on CIC and UNSW. Two CIC snapshots use different digest keys. Model and score hashes, archived accuracy, target F6 bytes and source group separation passed for 18 runs. Full baseline metrics are in baseline/baseline_metrics.csv.

V7 uses 20,000 randomly sampled training records per source and seed, plus 20,000 matched target records with fixed sampling seed 730. The grid covers 288 main cells and 108 imbalance comparisons. BRF draws equal class counts per tree. Vote averages seven probabilities after logistic calibration on source calibration rows. Weighted, undersampled and cost3 are RF variants. Unweighted RF also differs in leaf size. AP is average precision. Calibration error uses ten bins.

F11 adds five derived features to F6. Source medians and signed log transformation apply to all columns including the existing logs. No source column was constant. Protocol and directional bytes remain excluded due to unresolved alignment. Downstream experiments use a fixed F11 weighted forest with 32 trees, depth 10 and minimum leaf size 4. Its source-calibrated threshold is 0.5. The grid uses raw probabilities except Vote and V6. Figure 2 compares calibrated results against V6. The calibrated model averages 48.94% balanced accuracy. E5 and E6 false-positive rates exceed 96%.

    experiment  balanced  recall     fpr  macro_f1
            E1   0.62161 0.31986 0.07664   0.56054
            E2   0.53979 0.19176 0.11218   0.19215
            E3   0.48542 0.49648 0.52563   0.43480
            E4   0.35088 0.34049 0.63874   0.25788
            E5   0.49603 0.96023 0.96817   0.19016
            E6   0.44267 0.84588 0.96054   0.34117
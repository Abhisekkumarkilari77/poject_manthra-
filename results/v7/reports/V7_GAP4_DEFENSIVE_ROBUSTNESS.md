# Gap 4 · Measurement quality

R0 uses clean observations. R1 to R3 add uniform duration jitter of ±1%, ±5% and ±10%. R4 drops about 5% of durations and fills with the training median. R5 rounds packet rates. R6 rounds duration to milliseconds as a timestamp precision proxy. R7 combines moderate jitter, millisecond rounding, missingness and rate rounding. Rate and log duration are recomputed when duration changes. Flags cover missing values, negatives, inconsistent packet totals and zero totals. Stress metrics include flagged rows.

Across 144 cells there were zero numerical failures. Worst mild-noise drops were 1.27 points for balanced accuracy and 3.09 points for recall. Stable predictions can still be wrong. The 216 historical configurations and 43,200 records remain in V6. The original black-box robustness conclusion stays partial.

    condition  balanced  recall     fpr  consistency  quality_failure
           R0   0.48940 0.52578 0.54698      1.00000          0.00160
           R1   0.48784 0.52208 0.54640      0.99712          0.00160
           R2   0.48747 0.52093 0.54599      0.99282          0.00160
           R3   0.48782 0.52148 0.54585      0.98774          0.00160
           R4   0.48711 0.51639 0.54217      0.98793          0.05219
           R5   0.48991 0.52640 0.54659      0.99900          0.00160
           R6   0.47400 0.50354 0.55554      0.91865          0.00158
           R7   0.47301 0.49623 0.55022      0.90927          0.04987
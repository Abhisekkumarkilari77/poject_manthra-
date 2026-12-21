# Proposed system evaluation

## Gap 1 · Cross-benchmark transfer

The uniform PCAP experiment is blocked. The separate CSV comparison uses packet counts, duration and protocol. The historical and new runs share direction, seed and cap identifiers but differ in cohort construction. Changes are descriptive.

**0/36 checks passed** with 0 prediction collapses.

| Direction | Source cap | Balanced accuracy | Attack recall | FPR | Change in balanced accuracy (pp) |
|---|---:|---:|---:|---:|---:|
| E1 | 5% | 49.38% | 0.13% | 1.37% | -8.18 |
| E1 | 10% | 48.31% | 0.15% | 3.53% | -12.67 |
| E2 | 5% | 57.28% | 26.47% | 11.90% | +4.79 |
| E2 | 10% | 61.98% | 37.56% | 13.59% | +8.08 |
| E3 | 5% | 44.71% | 6.56% | 17.13% | +3.65 |
| E3 | 10% | 44.17% | 3.97% | 15.63% | +3.87 |
| E4 | 5% | 41.27% | 2.54% | 19.99% | +9.08 |
| E4 | 10% | 43.02% | 3.56% | 17.53% | +10.04 |
| E5 | 5% | 61.80% | 98.15% | 74.54% | +2.40 |
| E5 | 10% | 58.46% | 99.54% | 82.61% | +0.36 |
| E6 | 5% | 35.89% | 26.92% | 55.15% | -4.61 |
| E6 | 10% | 32.25% | 32.76% | 68.27% | -9.25 |

All checks averaged 48.21% balanced accuracy, 28.19% attack recall and 31.77% FPR.

## Gaps 2 and 3 · Frozen historical classifiers

These scores use the 18 frozen F6 runs. They do not validate the new Gap 1 models.

Fusion AURC was 0.6117 against 0.5420 for the best single control. Mean paired improvement was -26.10% with a 95% lower bound of -48.11%.

Gap 2 status is **not_filled**. Gap 3 status is **not_filled**.

| Coverage target | Mean coverage | Mean FPR | FPR within cap | No automatic recall loss | All per-run constraints | Impossible even with perfect inspection |
|---|---:|---:|---:|---:|---:|---:|
| 80% | 99.66% | 9.63% | 13/18 | 12/18 | 9/18 | 1/18 |
| 95% | 99.66% | 9.63% | 15/18 | 12/18 | 11/18 | 3/18 |

The uncertainty comparator uses U alone. Prior comparisons that used distance as the uncertainty baseline are not equivalent.

## Gap 5 · Mixed-cohort SHAP deletion

The original signed mean-background score cleared 0.05 in 5/18 runs. The balanced source background cleared it in 4/18. The opposite-class sensitivity check cleared it in 4/18.

Each mixed cohort has 500 distinct rows. Maximum raw probability additivity RMSE was 6.13e-14. Historical mixed-cohort randomization cosine reached 0.3683.

This extension does not replace the original adversarial-pair evaluation. The earlier checks and all passed gaps remain separate.

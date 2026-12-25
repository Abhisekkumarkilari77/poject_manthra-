# Final scientific audit

**4 verified, 3 partially verified, 4 unsupported, 0 blocked, 0 not implemented.** All 11 gaps are implemented. Implementation says the code exists and runs. Scientific status says whether the evidence supports the claim.

| ID | Gap | Implementation | Scientific status | Measured result |
| --- | --- | --- | --- | --- |
| G1 | Cross-dataset generalization | Complete | **Unsupported** | No variant (v1 to v6) passes. Best zero-shot network in the final study reaches macro-F1 0.629 from CIC to UNSW and catches 33.5% of attacks |
| G2 | Risk fusion reliability | Complete | **Unsupported** | Better in 9 and worse in 15 of 24 runs; on new seeds better in 7 and worse in 15 of 24. An earlier Filled status used a weaker comparator and was withdrawn |
| G3 | Selective prediction | Complete | **Verified** | 10 of 12 runs accepted, none breaks a limit, on the locked test and on fresh flows. The stricter 7% internal target was added after one run broke the limit |
| G4 | Measurement robustness | Complete | **Verified** | Met by the joint-loss network only; the other 7 models each miss a limit at least once |
| G5 | SHAP reliability | Complete | **Unsupported** | 9 of 24 limits met; only LightGBM on UNSW → UNSW meets all three |
| G6 | Computational efficiency | Complete | **Partially verified** | The one-signal rule passed all 12 within-dataset runs once and 11 of 12 when repeated; cross-dataset runs mostly fail (15, then 13, of 24 overall) |
| G7 | Data leakage prevention | Complete | **Verified** | No shared group, 192 of 192 scores recomputed, 22 final files unchanged. Flows that differ only in duration remain: 70.2% of CIC and 91.6% of UNSW test flows |
| G8 | Feature compatibility | Complete | **Partially verified** | Units and definitions match. log_duration alone passes, but it was chosen with labels of both datasets, so the zero-shot claim is not supported |
| G9 | Black-box adversarial robustness | Complete | **Verified** | 88.4% on CIC and 80.6% on UNSW, macro-F1 higher than the reference on both. Within-dataset only: 6.9% from CIC to UNSW |
| G10 | Concept drift resilience | Complete | **Partially verified** | Met (0.6 points; 47.0% and 9.1% of windows), but the mark was written after the results |
| G11 | Robust optimization | Complete | **Unsupported** | 3 of 4 limits met; UNSW → CIC falls by 0.129 |

"Verified" means that a limit written before the test was met on these two datasets. It does not mean the claim holds on other networks.

## Corrections to earlier claims

| Gap | Earlier claim | Correct result |
|---|---|---|
| G2 | Filled | Unsupported. The pass used novelty alone, a weaker comparator than the one in the locked mark |
| G8 | Filled, with no target label used | Partially verified. The feature was chosen with labels of both datasets |
| G9 | 82% and 41% of attacks kept by the old network | 79.3% and 26.1%. The earlier values were averages over several attacks |
| G11 | Retraining gives identical files | Not shown. The comparison used a backup that already held the retrained file |

## Threats to validity

- **The final test is not fully blind.** Both datasets were used in earlier studies of this project. The set-aside groups were untouched by the development of this study only.
- **Seeds are not new data.** All seeds draw from one pool.
- **Near copies.** 70.2% of CIC and 91.6% of UNSW final flows match a training flow in everything but duration. Without them the adversarial network scores 0.971 instead of 0.960 on CIC and 0.840 instead of 0.856 on UNSW.
- **Simulated attacks.** Changes were made to flow records, not to live traffic.
- **Controls added late.** The two 30-epoch controls were added after the development sweep and before the final test. They changed no limit and no selection.
- **Dataset quality.** CIC-IDS2017 has known labelling and flow-construction errors, and each dataset comes from one laboratory.

## Uncommitted files

The model backups, some models for seeds 33, 55 and 77, and many older result files are not in Git. They were left as they are. Nothing was deleted.

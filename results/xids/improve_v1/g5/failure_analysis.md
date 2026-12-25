# G5: why explanation signals do not find wrong decisions reliably

Judged set F (strength, conflict and spread) meets all three limits in 1 of 12 cases. All must meet them, so the result is **EXPLORATORY_UNSUPPORTED**.

| set | mean_auroc | lowest_auroc | mean_error_recall | cases_meeting_all_limits |
|---|---|---|---|---|
| A | 0.800 | 0.665 | 0.666 | 2 |
| B | 0.800 | 0.665 | 0.666 | 2 |
| C | 0.760 | 0.484 | 0.586 | 0 |
| D | 0.728 | 0.503 | 0.582 | 1 |
| E | 0.609 | 0.462 | 0.364 | 0 |
| F | 0.821 | 0.617 | 0.764 | 1 |
| G | 0.842 | 0.689 | 0.786 | 1 |
| H | 0.800 | 0.647 | 0.665 | 2 |
| T | 0.876 | 0.738 | 0.757 | 4 |
| constant | 0.500 | 0.500 | 0.000 | 0 |

A entropy, B uncertainty, C strength, D conflict, E spread, F all explanation signals, G entropy + explanations, H entropy + uncertainty, T tree on G (extra, never judged).

## Failed gates

| direction | detector | seed | metric | threshold | value | deficit |
|---|---|---|---|---|---|---|
| CIC_to_UNSW | lightgbm | 11 | AUROC of wrong decisions | >= 0.8 | 0.704 | 0.096 |
| CIC_to_UNSW | lightgbm | 11 | wrong decisions flagged | >= 0.8 | 0.509 | 0.291 |
| CIC_to_UNSW | lightgbm | 11 | correct decisions flagged | <= 0.2 | 0.227 | 0.027 |
| CIC_to_UNSW | lightgbm | 22 | wrong decisions flagged | >= 0.8 | 0.630 | 0.170 |
| CIC_to_UNSW | lightgbm | 22 | correct decisions flagged | <= 0.2 | 0.229 | 0.029 |
| CIC_to_UNSW | lightgbm | 42 | AUROC of wrong decisions | >= 0.8 | 0.617 | 0.183 |
| CIC_to_UNSW | lightgbm | 42 | wrong decisions flagged | >= 0.8 | 0.414 | 0.386 |
| CIC_to_UNSW | lightgbm | 42 | correct decisions flagged | <= 0.2 | 0.330 | 0.130 |
| UNSW_to_CIC | lightgbm | 11 | wrong decisions flagged | >= 0.8 | 0.792 | 0.008 |
| UNSW_to_CIC | lightgbm | 11 | correct decisions flagged | <= 0.2 | 0.223 | 0.023 |
| UNSW_to_CIC | lightgbm | 22 | wrong decisions flagged | >= 0.8 | 0.783 | 0.017 |
| UNSW_to_CIC | lightgbm | 22 | correct decisions flagged | <= 0.2 | 0.268 | 0.068 |
| UNSW_to_CIC | lightgbm | 42 | correct decisions flagged | <= 0.2 | 0.216 | 0.016 |
| CIC_to_UNSW | net_full | 11 | wrong decisions flagged | >= 0.8 | 0.696 | 0.104 |
| CIC_to_UNSW | net_full | 22 | wrong decisions flagged | >= 0.8 | 0.767 | 0.033 |
| UNSW_to_CIC | net_full | 11 | correct decisions flagged | <= 0.2 | 0.277 | 0.077 |
| UNSW_to_CIC | net_full | 22 | correct decisions flagged | <= 0.2 | 0.283 | 0.083 |
| UNSW_to_CIC | net_full | 42 | correct decisions flagged | <= 0.2 | 0.281 | 0.081 |

Evidence: `g5/detector_metrics.csv`.

## Checked causes

1. **The ranking itself is too weak, not only the cut-off.** With the best possible cut-off, chosen on the evaluation labels, F still finds 80% of wrong decisions within the 20% false-flag limit in only 3 of 12 cases (`diagnostic_best_threshold.csv`).
2. **The cut-off does not carry over.** False flags were at most 20% on calibration flows, but above that on evaluation flows in 9 of 12 cases. Both parts hold different groups of near-identical flows.
3. **The score mostly follows the predicted class.** Among attack flows its AUROC is 0.00 to 0.34, below 0.5 in 9 of 9 cases where it is defined. Correctly found attacks are then flagged and missed attacks are passed (`subgroup_metrics.csv`).
4. **The signals are noisy.** The same 1,000 flows explained twice with 20 random orders each give rank correlations down to -0.50 (spread, CIC_to_UNSW, lightgbm, seed 22); below 0.7 in 16 of 36 checks (`shap_stability.csv`).

## Does an explanation add anything?

F has a clearly higher AUROC than entropy in 4 of 12 cases and a clearly lower one in 3. Added to entropy and uncertainty (G minus H) it is clearly better in 4 and clearly worse in 0. "Clearly" means that the 95% interval excludes zero. So explanations carry some extra information in some cases, mainly LightGBM from UNSW to CIC, but not enough for the limits.

## Not checked

Hypothesis: more random orders make the signals steadier and F better. Only the noise itself was measured, not its effect on F. The tree T does better on average, but it was registered as an extra and cannot be made the judged set afterwards.

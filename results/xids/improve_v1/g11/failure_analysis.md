# G11: why the generalization term does not pass

The registered test compares V-REx with 250 labels against the same network without it and the same 250 labels. Both directions must gain at least 0.01. One does, so the result is **EXPLORATORY_UNSUPPORTED**.

- UNSW to CIC: **+0.064** macro-F1 (95% interval +0.030 to +0.089), better in 3 of 3 seeds.
- CIC to UNSW: **-0.022** (95% interval -0.036 to -0.002), better in 0 of 3 seeds.

| direction | comparison | lam | macro_f1 | reference_macro_f1 | mean_gain | low | high | seeds_better |
|---|---|---|---|---|---|---|---|---|
| CIC_to_UNSW | vrex 0 minus control 0 | 0.010 | 0.525 | 0.524 | 0.001 | -0.000 | 0.002 | 2 |
| CIC_to_UNSW | vrex 100 minus control 100 | 1.000 | 0.650 | 0.645 | 0.005 | -0.002 | 0.014 | 3 |
| CIC_to_UNSW | vrex 250 minus control 250 | 1.000 | 0.632 | 0.654 | -0.022 | -0.036 | -0.002 | 0 |
| CIC_to_UNSW | vrex 500 minus control 500 | 0.100 | 0.633 | 0.636 | -0.003 | -0.008 | 0.009 | 1 |
| CIC_to_UNSW | coral 0 minus control 0 | 0.100 | 0.505 | 0.524 | -0.019 | -0.026 | -0.011 | 1 |
| CIC_to_UNSW | coral 100 minus control 100 | 0.010 | 0.628 | 0.645 | -0.016 | -0.022 | -0.010 | 0 |
| CIC_to_UNSW | coral 250 minus control 250 | 0.010 | 0.630 | 0.654 | -0.023 | -0.031 | -0.010 | 0 |
| CIC_to_UNSW | coral 500 minus control 500 | 0.010 | 0.622 | 0.636 | -0.013 | -0.024 | 0.009 | 0 |
| CIC_to_UNSW | vrex 250 minus control 500 | 1.000 | 0.632 | 0.636 | -0.004 | -0.060 | 0.023 | 1 |
| CIC_to_UNSW | control 250 minus control 0 | 0.000 | 0.654 | 0.524 | 0.130 | 0.084 | 0.198 | 3 |
| CIC_to_UNSW | vrex 250 minus control 0 | 1.000 | 0.632 | 0.524 | 0.108 | 0.054 | 0.192 | 3 |
| UNSW_to_CIC | vrex 0 minus control 0 | 0.010 | 0.592 | 0.591 | 0.001 | 0.001 | 0.002 | 2 |
| UNSW_to_CIC | vrex 100 minus control 100 | 1.000 | 0.824 | 0.776 | 0.048 | 0.040 | 0.055 | 3 |
| UNSW_to_CIC | vrex 250 minus control 250 | 1.000 | 0.832 | 0.769 | 0.064 | 0.030 | 0.089 | 3 |
| UNSW_to_CIC | vrex 500 minus control 500 | 1.000 | 0.825 | 0.779 | 0.046 | 0.026 | 0.062 | 3 |
| UNSW_to_CIC | coral 0 minus control 0 | 0.010 | 0.588 | 0.591 | -0.002 | -0.011 | 0.006 | 1 |
| UNSW_to_CIC | coral 100 minus control 100 | 0.100 | 0.785 | 0.776 | 0.009 | 0.006 | 0.013 | 2 |
| UNSW_to_CIC | coral 250 minus control 250 | 0.010 | 0.770 | 0.769 | 0.001 | -0.001 | 0.002 | 2 |
| UNSW_to_CIC | coral 500 minus control 500 | 0.010 | 0.778 | 0.779 | -0.001 | -0.003 | 0.001 | 1 |
| UNSW_to_CIC | vrex 250 minus control 500 | 1.000 | 0.832 | 0.779 | 0.053 | 0.022 | 0.078 | 3 |
| UNSW_to_CIC | control 250 minus control 0 | 0.000 | 0.769 | 0.591 | 0.178 | 0.080 | 0.268 | 3 |
| UNSW_to_CIC | vrex 250 minus control 0 | 1.000 | 0.832 | 0.591 | 0.242 | 0.150 | 0.327 | 3 |

## Failed gates

| direction | detector | metric | threshold | value | deficit |
|---|---|---|---|---|---|
| CIC_to_UNSW | network, lambda 1.0 | mean macro-F1 gain, same labels | >= 0.01 | -0.022 | 0.032 |
| CIC_to_UNSW | network, lambda 1.0 | lower end of the 95% interval | >= 0.0 | -0.036 | 0.036 |

Evidence: `g11/paired_comparisons.csv`.

## Checked causes for CIC to UNSW

1. **It buys recall with false alarms.** With V-REx, attack recall goes from 0.549 to 0.636, but false alarms go from 0.056 to 0.086. Only about 3% of these flows are attacks, so the false alarms weigh more. AUROC does not improve (0.878 to 0.877).
2. **A better threshold would not rescue it.** With the best possible threshold for both networks, chosen on the evaluation labels, the gains per seed are -0.071, -0.011, +0.013 (`diagnostic_best_threshold.csv`).
3. **Choosing lambda on calibration flows misled.** The chosen lambda had the highest calibration score, yet it lost on evaluation flows in all three seeds.

## Likely cause, not proven

Too few attacks: 250 UNSW labels hold 7 to 14 attacks (CIC 39 to 45), and the 500 calibration labels 21 to 31 (CIC 53 to 71). A test would repeat the comparison with equal numbers of attacks in both directions.

## What the labels do and what the method does

250 labels alone (with 500 more for the threshold) add +0.130 (CIC to UNSW) and +0.178 (UNSW to CIC). That is far more than V-REx adds. Without target labels V-REx adds +0.001 and +0.001, which is nothing useful. CORAL, the extra method, does not help.

V-REx with 250 labels against the control with 500 is -0.004 and +0.053. This is only described: a "no worse than" test needs a margin agreed with the supervisor.

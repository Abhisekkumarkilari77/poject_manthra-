# G6: why the chosen policy fails

The policy was chosen on calibration flows. It meets both limits in 6 of 12 cases. All must meet them, so the result is **EXPLORATORY_UNSUPPORTED**.

| direction | detector | seed | selector | budget | calibration_coverage | error_coverage | time_saving | worst_repeat_saving | meets_both |
|---|---|---|---|---|---|---|---|---|---|
| CIC_to_UNSW | lightgbm | 11 | combined | 0.100 | 0.925 | 0.286 | 0.911 | 0.883 | False |
| CIC_to_UNSW | lightgbm | 22 | combined | 0.100 | 0.965 | 0.723 | 0.881 | 0.872 | False |
| CIC_to_UNSW | lightgbm | 42 | combined | 0.100 | 0.930 | 0.587 | 0.881 | 0.872 | False |
| CIC_to_UNSW | net_full | 11 | combined | 0.200 | 0.920 | 0.103 | 0.751 | 0.678 | False |
| CIC_to_UNSW | net_full | 22 | combined | 0.300 | 0.871 | 0.761 | 0.662 | 0.642 | False |
| CIC_to_UNSW | net_full | 42 | combined | 0.300 | 0.934 | 0.850 | 0.675 | 0.587 | True |
| UNSW_to_CIC | lightgbm | 11 | combined | 0.500 | 0.971 | 0.922 | 0.392 | 0.195 | False |
| UNSW_to_CIC | lightgbm | 22 | combined | 0.400 | 0.970 | 0.825 | 0.605 | 0.450 | True |
| UNSW_to_CIC | lightgbm | 42 | combined | 0.500 | 0.958 | 0.883 | 0.658 | 0.354 | True |
| UNSW_to_CIC | net_full | 11 | combined | 0.200 | 0.903 | 0.948 | 0.750 | 0.624 | True |
| UNSW_to_CIC | net_full | 22 | combined | 0.300 | 0.952 | 0.977 | 0.675 | 0.630 | True |
| UNSW_to_CIC | net_full | 42 | combined | 0.300 | 0.949 | 0.966 | 0.632 | 0.606 | True |

## Failed gates

| direction | detector | seed | metric | threshold | value | deficit |
|---|---|---|---|---|---|---|
| CIC_to_UNSW | lightgbm | 11 | wrong decisions explained | >= 0.8 | 0.286 | 0.514 |
| CIC_to_UNSW | lightgbm | 22 | wrong decisions explained | >= 0.8 | 0.723 | 0.077 |
| CIC_to_UNSW | lightgbm | 42 | wrong decisions explained | >= 0.8 | 0.587 | 0.213 |
| CIC_to_UNSW | net_full | 11 | wrong decisions explained | >= 0.8 | 0.103 | 0.697 |
| CIC_to_UNSW | net_full | 22 | wrong decisions explained | >= 0.8 | 0.761 | 0.039 |
| UNSW_to_CIC | lightgbm | 11 | time saved | >= 0.5 | 0.392 | 0.108 |

Evidence: `g6/chosen_policies.csv`. Each case uses 2,000 evaluation flows with 63 to 1132 wrong decisions.

## Checked causes

1. **The budget chosen on calibration flows is too small for other flows.** Every chosen policy covered at least 85% on calibration flows; 5 of 12 fall below 80% on evaluation flows, all from CIC_to_UNSW.
2. **Correct decisions fill the budget.** In the failed cases the calibration cut-off is passed by 27% to 33% of evaluation flows, but the budget explains only 10% to 30%. Without that cap, coverage would be 75% to 95% instead of 10% to 76% (columns `stream_share`, `stream_coverage`). In UNSW about 40% of evaluation flows belong to the ten largest groups of near-identical flows, so one group can use up a small budget.
3. **Timing was unsteady.** Explaining all flows took up to 2.8 times longer in one repeat than in another for the same case. CPU use was checked before a repeat, not during it. Other programs are the likely cause, but this was not measured.

## A pass that should not be trusted

Explaining a share b of the flows cannot save much more than 1 - b of the time. Savings more than 3 points above that: UNSW_to_CIC, lightgbm, seed 42: 65.8% saved while 50% of flows are explained, worst repeat 35.4%. The matrix still counts such a case as met, but it is timing noise. The rules did not say how to combine the five repeats: this report uses medians. With the slowest repeat instead, 4 of 12 cases would pass. A 50% budget cannot safely save 50% of the time.

## Seen afterwards, not a result

A fixed budget with the small error model would meet both limits in 7 (30%), 10 (40%) and 8 (50%) of 12 cases. This was read from evaluation flows. It is an idea for a new study, not evidence.

Entropy and uncertainty select the same flows in a two-class task; differences between their times are noise too.

# Final statistical analysis

Six seeds: 11, 22 and 42 (used for selection) and 101, 202 and 303 (used only for the final test).

## How to read this

- **Seed intervals** are 95% t intervals over six training runs. All runs share one pool of flows, so they show training and sampling variation, not variation between networks.
- **p** is an exact paired sign-flip test. With six seeds its smallest possible value is 0.031. After Holm correction for 24 or 44 tests in a family, no comparison can reach 0.05. **No result here is claimed as statistically significant after correction.** The evidence is the size of the effect and its consistency across seeds.
- **Runs clearly better or worse** count runs whose own 95% bootstrap interval is above or below zero. The bootstrap resamples whole flow groups, 300 times.

## Acceptance criteria

| Gap | Criterion | Mean | 95% interval over seeds | Limit | Mean, new seeds only |
| --- | --- | --- | --- | --- | --- |
| G5 | E01 lightgbm: wrong decisions flagged | 0.391 | [0.153, 0.629] | >= 0.80 | 0.348 |
| G5 | E01 lightgbm: correct decisions flagged | 0.183 | [0.174, 0.193] | <= 0.20 | 0.179 |
| G5 | E01 lightgbm: error-detection AUROC | 0.749 | [0.690, 0.809] | >= 0.80 | 0.734 |
| G5 | E01 net_full: wrong decisions flagged | 0.290 | [0.137, 0.443] | >= 0.80 | 0.250 |
| G5 | E01 net_full: correct decisions flagged | 0.181 | [0.173, 0.188] | <= 0.20 | 0.177 |
| G5 | E01 net_full: error-detection AUROC | 0.518 | [0.418, 0.617] | >= 0.80 | 0.473 |
| G5 | E02 lightgbm: wrong decisions flagged | 0.996 | [0.991, 1.000] | >= 0.80 | 0.994 |
| G5 | E02 lightgbm: correct decisions flagged | 0.178 | [0.161, 0.196] | <= 0.20 | 0.171 |
| G5 | E02 lightgbm: error-detection AUROC | 0.962 | [0.956, 0.969] | >= 0.80 | 0.964 |
| G5 | E02 net_full: wrong decisions flagged | 0.308 | [0.057, 0.559] | >= 0.80 | 0.250 |
| G5 | E02 net_full: correct decisions flagged | 0.171 | [0.169, 0.173] | <= 0.20 | 0.170 |
| G5 | E02 net_full: error-detection AUROC | 0.723 | [0.612, 0.834] | >= 0.80 | 0.687 |
| G5 | E03 lightgbm: wrong decisions flagged | 0.056 | [0.017, 0.096] | >= 0.80 | 0.041 |
| G5 | E03 lightgbm: correct decisions flagged | 0.040 | [0.005, 0.074] | <= 0.20 | 0.020 |
| G5 | E03 lightgbm: error-detection AUROC | 0.386 | [0.183, 0.588] | >= 0.80 | 0.426 |
| G5 | E03 net_full: wrong decisions flagged | 0.600 | [0.168, 1.032] | >= 0.80 | 0.576 |
| G5 | E03 net_full: correct decisions flagged | 0.244 | [0.049, 0.439] | <= 0.20 | 0.309 |
| G5 | E03 net_full: error-detection AUROC | 0.727 | [0.582, 0.872] | >= 0.80 | 0.689 |
| G5 | E04 lightgbm: wrong decisions flagged | 0.970 | [0.961, 0.979] | >= 0.80 | 0.976 |
| G5 | E04 lightgbm: correct decisions flagged | 0.736 | [0.640, 0.832] | <= 0.20 | 0.740 |
| G5 | E04 lightgbm: error-detection AUROC | 0.838 | [0.790, 0.886] | >= 0.80 | 0.809 |
| G5 | E04 net_full: wrong decisions flagged | 0.231 | [0.065, 0.397] | >= 0.80 | 0.195 |
| G5 | E04 net_full: correct decisions flagged | 0.337 | [0.285, 0.390] | <= 0.20 | 0.334 |
| G5 | E04 net_full: error-detection AUROC | 0.335 | [0.226, 0.444] | >= 0.80 | 0.321 |
| G9 | E01 adv_atk_pair: recall after the strongest attack | 0.884 | [0.866, 0.903] | >= 0.70 | 0.888 |
| G9 | E01 adv_atk_pair: macro-F1 drop from net_full | -0.012 | [-0.013, -0.010] | <= 0.01 | -0.011 |
| G9 | E02 adv_atk_pair: recall after the strongest attack | 0.806 | [0.742, 0.870] | >= 0.70 | 0.769 |
| G9 | E02 adv_atk_pair: macro-F1 drop from net_full | -0.034 | [-0.043, -0.026] | <= 0.01 | -0.036 |
| G11 | E01 within_long: macro-F1 loss from net_base | -0.011 | [-0.018, -0.003] | <= 0.01 | -0.015 |
| G11 | E02 within_long: macro-F1 loss from net_base | -0.024 | [-0.028, -0.019] | <= 0.01 | -0.026 |
| G11 | E03 within_long: macro-F1 gain over net_base | 0.151 | [0.085, 0.217] | >= 0.01 | 0.180 |
| G11 | E04 within_long: macro-F1 gain over net_base | -0.129 | [-0.194, -0.064] | >= 0.01 | -0.143 |

## Paired bootstrap within each run

| Model | Reference | Direction | Mean macro-F1 difference | Runs clearly better | Runs clearly worse |
| --- | --- | --- | --- | --- | --- |
| ablate_exp | net_base | CIC → CIC | -0.009 | 0 of 6 | 6 of 6 |
| ablate_exp | net_base | UNSW → UNSW | -0.022 | 0 of 6 | 6 of 6 |
| ablate_exp | net_base | CIC → UNSW | +0.016 | 4 of 6 | 1 of 6 |
| ablate_exp | net_base | UNSW → CIC | +0.009 | 4 of 6 | 1 of 6 |
| ablate_gen | net_base | CIC → CIC | -0.009 | 0 of 6 | 6 of 6 |
| ablate_gen | net_base | UNSW → UNSW | -0.023 | 0 of 6 | 6 of 6 |
| ablate_gen | net_base | CIC → UNSW | +0.006 | 2 of 6 | 1 of 6 |
| ablate_gen | net_base | UNSW → CIC | +0.022 | 4 of 6 | 2 of 6 |
| ablate_rob | net_base | CIC → CIC | -0.001 | 1 of 6 | 3 of 6 |
| ablate_rob | net_base | UNSW → UNSW | -0.006 | 0 of 6 | 3 of 6 |
| ablate_rob | net_base | CIC → UNSW | -0.001 | 3 of 6 | 2 of 6 |
| ablate_rob | net_base | UNSW → CIC | -0.005 | 2 of 6 | 3 of 6 |
| adaptive | net_base | CIC → CIC | -0.003 | 2 of 6 | 3 of 6 |
| adaptive | net_base | UNSW → UNSW | -0.005 | 1 of 6 | 3 of 6 |
| adaptive | net_base | CIC → UNSW | +0.040 | 5 of 6 | 1 of 6 |
| adaptive | net_base | UNSW → CIC | -0.037 | 2 of 6 | 4 of 6 |
| adv_atk_pair | net_full | CIC → CIC | +0.012 | 6 of 6 | 0 of 6 |
| adv_atk_pair | net_full | UNSW → UNSW | +0.034 | 6 of 6 | 0 of 6 |
| adv_atk_pair | net_full | CIC → UNSW | +0.118 | 6 of 6 | 0 of 6 |
| adv_atk_pair | net_full | UNSW → CIC | -0.102 | 0 of 6 | 6 of 6 |
| adv_atk_pair | net_full_long | CIC → CIC | -0.005 | 0 of 6 | 3 of 6 |
| adv_atk_pair | net_full_long | UNSW → UNSW | -0.007 | 0 of 6 | 5 of 6 |
| adv_atk_pair | net_full_long | CIC → UNSW | -0.009 | 4 of 6 | 2 of 6 |
| adv_atk_pair | net_full_long | UNSW → CIC | +0.019 | 4 of 6 | 2 of 6 |
| cross_heavy | net_base | CIC → CIC | -0.011 | 0 of 6 | 6 of 6 |
| cross_heavy | net_base | UNSW → UNSW | -0.032 | 0 of 6 | 6 of 6 |
| cross_heavy | net_base | CIC → UNSW | +0.003 | 3 of 6 | 2 of 6 |
| cross_heavy | net_base | UNSW → CIC | +0.002 | 3 of 6 | 2 of 6 |
| full_fixed | net_base | CIC → CIC | -0.010 | 0 of 6 | 6 of 6 |
| full_fixed | net_base | UNSW → UNSW | -0.028 | 0 of 6 | 6 of 6 |
| full_fixed | net_base | CIC → UNSW | +0.005 | 2 of 6 | 3 of 6 |
| full_fixed | net_base | UNSW → CIC | +0.007 | 2 of 6 | 2 of 6 |
| gradnorm | net_base | CIC → CIC | -0.012 | 0 of 6 | 6 of 6 |
| gradnorm | net_base | UNSW → UNSW | -0.030 | 0 of 6 | 6 of 6 |
| gradnorm | net_base | CIC → UNSW | +0.005 | 4 of 6 | 2 of 6 |
| gradnorm | net_base | UNSW → CIC | +0.006 | 4 of 6 | 1 of 6 |
| net_base_long | net_base | CIC → CIC | +0.011 | 6 of 6 | 0 of 6 |
| net_base_long | net_base | UNSW → UNSW | +0.029 | 6 of 6 | 0 of 6 |
| net_base_long | net_base | CIC → UNSW | +0.071 | 6 of 6 | 0 of 6 |
| net_base_long | net_base | UNSW → CIC | -0.090 | 0 of 6 | 6 of 6 |
| net_full | lightgbm | CIC → CIC | -0.041 | 0 of 6 | 6 of 6 |
| net_full | lightgbm | UNSW → UNSW | -0.088 | 0 of 6 | 6 of 6 |
| net_full | lightgbm | CIC → UNSW | -0.008 | 1 of 6 | 4 of 6 |
| net_full | lightgbm | UNSW → CIC | +0.245 | 6 of 6 | 0 of 6 |
| net_full | net_base | CIC → CIC | -0.010 | 0 of 6 | 6 of 6 |
| net_full | net_base | UNSW → UNSW | -0.028 | 0 of 6 | 6 of 6 |
| net_full | net_base | CIC → UNSW | +0.005 | 2 of 6 | 3 of 6 |
| net_full | net_base | UNSW → CIC | +0.007 | 2 of 6 | 2 of 6 |
| within_heavy | net_base | CIC → CIC | -0.003 | 2 of 6 | 3 of 6 |
| within_heavy | net_base | UNSW → UNSW | -0.011 | 0 of 6 | 5 of 6 |
| within_heavy | net_base | CIC → UNSW | +0.010 | 3 of 6 | 1 of 6 |
| within_heavy | net_base | UNSW → CIC | -0.027 | 1 of 6 | 4 of 6 |
| within_long | lightgbm | CIC → CIC | -0.020 | 0 of 6 | 6 of 6 |
| within_long | lightgbm | UNSW → UNSW | -0.036 | 0 of 6 | 6 of 6 |
| within_long | lightgbm | CIC → UNSW | +0.138 | 6 of 6 | 0 of 6 |
| within_long | lightgbm | UNSW → CIC | +0.109 | 6 of 6 | 0 of 6 |
| within_long | net_base | CIC → CIC | +0.011 | 6 of 6 | 0 of 6 |
| within_long | net_base | UNSW → UNSW | +0.024 | 6 of 6 | 0 of 6 |
| within_long | net_base | CIC → UNSW | +0.151 | 6 of 6 | 0 of 6 |
| within_long | net_base | UNSW → CIC | -0.129 | 0 of 6 | 6 of 6 |
| within_long | net_base_long | CIC → CIC | -0.001 | 1 of 6 | 3 of 6 |
| within_long | net_base_long | UNSW → UNSW | -0.005 | 0 of 6 | 4 of 6 |
| within_long | net_base_long | CIC → UNSW | +0.080 | 5 of 6 | 1 of 6 |
| within_long | net_base_long | UNSW → CIC | -0.039 | 2 of 6 | 4 of 6 |

## Tests over seeds

| Family | Direction | A | B | A minus B | 95% interval over seeds | p | p, Holm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| G9 recall after attack | CIC → CIC | adv_atk_pair | net_full | +0.104 | [+0.041, +0.168] | 0.062 | 0.625 |
| G9 recall after attack | CIC → CIC | adv_atk_pair | net_base | +0.801 | [+0.741, +0.861] | 0.031 | 0.625 |
| G9 recall after attack | CIC → CIC | adv_atk_pair | lightgbm | +0.174 | [+0.168, +0.181] | 0.031 | 0.625 |
| G9 recall after attack | CIC → CIC | adv_atk_pair | monotone_lgbm | -0.057 | [-0.072, -0.042] | 0.031 | 0.625 |
| G9 recall after attack | CIC → CIC | adv_atk_pair | net_full_long | +0.082 | [+0.029, +0.135] | 0.031 | 0.625 |
| G9 recall after attack | UNSW → UNSW | adv_atk_pair | net_full | +0.549 | [+0.409, +0.689] | 0.031 | 0.625 |
| G9 recall after attack | UNSW → UNSW | adv_atk_pair | net_base | +0.684 | [+0.582, +0.786] | 0.031 | 0.625 |
| G9 recall after attack | UNSW → UNSW | adv_atk_pair | lightgbm | +0.666 | [+0.610, +0.723] | 0.031 | 0.625 |
| G9 recall after attack | UNSW → UNSW | adv_atk_pair | monotone_lgbm | -0.050 | [-0.173, +0.073] | 0.438 | 0.750 |
| G9 recall after attack | UNSW → UNSW | adv_atk_pair | net_full_long | +0.359 | [+0.167, +0.551] | 0.031 | 0.625 |
| G9 recall after attack | CIC → UNSW | adv_atk_pair | net_full | +0.062 | [-0.015, +0.138] | 0.094 | 0.625 |
| G9 recall after attack | CIC → UNSW | adv_atk_pair | net_base | +0.069 | [-0.011, +0.149] | 0.062 | 0.625 |
| G9 recall after attack | CIC → UNSW | adv_atk_pair | lightgbm | +0.069 | [-0.010, +0.149] | 0.062 | 0.625 |
| G9 recall after attack | CIC → UNSW | adv_atk_pair | monotone_lgbm | +0.067 | [-0.014, +0.147] | 0.062 | 0.625 |
| G9 recall after attack | CIC → UNSW | adv_atk_pair | net_full_long | +0.044 | [-0.050, +0.138] | 0.375 | 0.750 |
| G9 recall after attack | UNSW → CIC | adv_atk_pair | net_full | +0.393 | [+0.109, +0.677] | 0.031 | 0.625 |
| G9 recall after attack | UNSW → CIC | adv_atk_pair | net_base | +0.174 | [+0.128, +0.221] | 0.031 | 0.625 |
| G9 recall after attack | UNSW → CIC | adv_atk_pair | lightgbm | +0.681 | [+0.634, +0.727] | 0.031 | 0.625 |
| G9 recall after attack | UNSW → CIC | adv_atk_pair | monotone_lgbm | +0.456 | [+0.213, +0.698] | 0.031 | 0.625 |
| G9 recall after attack | UNSW → CIC | adv_atk_pair | net_full_long | +0.548 | [+0.350, +0.747] | 0.031 | 0.625 |
| G11 macro-F1 | CIC → CIC | net_full | net_base | -0.010 | [-0.015, -0.005] | 0.031 | 1.000 |
| G11 macro-F1 | CIC → CIC | within_long | net_base | +0.011 | [+0.003, +0.018] | 0.031 | 1.000 |
| G11 macro-F1 | CIC → CIC | full_fixed | net_base | -0.010 | [-0.015, -0.005] | 0.031 | 1.000 |
| G11 macro-F1 | CIC → CIC | within_heavy | net_base | -0.003 | [-0.011, +0.004] | 0.281 | 1.000 |
| G11 macro-F1 | CIC → CIC | cross_heavy | net_base | -0.011 | [-0.018, -0.005] | 0.031 | 1.000 |
| G11 macro-F1 | CIC → CIC | adaptive | net_base | -0.003 | [-0.010, +0.004] | 0.281 | 1.000 |
| G11 macro-F1 | CIC → CIC | gradnorm | net_base | -0.012 | [-0.018, -0.006] | 0.031 | 1.000 |
| G11 macro-F1 | CIC → CIC | ablate_gen | net_base | -0.009 | [-0.014, -0.004] | 0.031 | 1.000 |
| G11 macro-F1 | CIC → CIC | ablate_rob | net_base | -0.001 | [-0.006, +0.005] | 0.812 | 1.000 |
| G11 macro-F1 | CIC → CIC | ablate_exp | net_base | -0.009 | [-0.013, -0.005] | 0.031 | 1.000 |
| G11 macro-F1 | CIC → CIC | net_base_long | net_base | +0.011 | [+0.006, +0.016] | 0.031 | 1.000 |
| G11 macro-F1 | UNSW → UNSW | net_full | net_base | -0.028 | [-0.036, -0.020] | 0.031 | 1.000 |
| G11 macro-F1 | UNSW → UNSW | within_long | net_base | +0.024 | [+0.019, +0.028] | 0.031 | 1.000 |
| G11 macro-F1 | UNSW → UNSW | full_fixed | net_base | -0.028 | [-0.036, -0.020] | 0.031 | 1.000 |
| G11 macro-F1 | UNSW → UNSW | within_heavy | net_base | -0.011 | [-0.018, -0.004] | 0.062 | 1.000 |
| G11 macro-F1 | UNSW → UNSW | cross_heavy | net_base | -0.032 | [-0.041, -0.024] | 0.031 | 1.000 |
| G11 macro-F1 | UNSW → UNSW | adaptive | net_base | -0.005 | [-0.016, +0.006] | 0.219 | 1.000 |
| G11 macro-F1 | UNSW → UNSW | gradnorm | net_base | -0.030 | [-0.036, -0.023] | 0.031 | 1.000 |
| G11 macro-F1 | UNSW → UNSW | ablate_gen | net_base | -0.023 | [-0.030, -0.016] | 0.031 | 1.000 |
| G11 macro-F1 | UNSW → UNSW | ablate_rob | net_base | -0.006 | [-0.013, +0.000] | 0.062 | 1.000 |
| G11 macro-F1 | UNSW → UNSW | ablate_exp | net_base | -0.022 | [-0.028, -0.017] | 0.031 | 1.000 |
| G11 macro-F1 | UNSW → UNSW | net_base_long | net_base | +0.029 | [+0.024, +0.034] | 0.031 | 1.000 |
| G11 macro-F1 | CIC → UNSW | net_full | net_base | +0.005 | [-0.010, +0.020] | 0.469 | 1.000 |
| G11 macro-F1 | CIC → UNSW | within_long | net_base | +0.151 | [+0.085, +0.217] | 0.031 | 1.000 |
| G11 macro-F1 | CIC → UNSW | full_fixed | net_base | +0.005 | [-0.010, +0.020] | 0.469 | 1.000 |
| G11 macro-F1 | CIC → UNSW | within_heavy | net_base | +0.010 | [-0.010, +0.031] | 0.188 | 1.000 |
| G11 macro-F1 | CIC → UNSW | cross_heavy | net_base | +0.003 | [-0.013, +0.019] | 0.625 | 1.000 |
| G11 macro-F1 | CIC → UNSW | adaptive | net_base | +0.040 | [+0.005, +0.075] | 0.062 | 1.000 |
| G11 macro-F1 | CIC → UNSW | gradnorm | net_base | +0.005 | [-0.011, +0.021] | 0.500 | 1.000 |
| G11 macro-F1 | CIC → UNSW | ablate_gen | net_base | +0.006 | [-0.012, +0.023] | 0.438 | 1.000 |
| G11 macro-F1 | CIC → UNSW | ablate_rob | net_base | -0.001 | [-0.011, +0.010] | 0.938 | 1.000 |
| G11 macro-F1 | CIC → UNSW | ablate_exp | net_base | +0.016 | [-0.008, +0.041] | 0.094 | 1.000 |
| G11 macro-F1 | CIC → UNSW | net_base_long | net_base | +0.071 | [+0.018, +0.125] | 0.031 | 1.000 |
| G11 macro-F1 | UNSW → CIC | net_full | net_base | +0.007 | [-0.033, +0.047] | 0.812 | 1.000 |
| G11 macro-F1 | UNSW → CIC | within_long | net_base | -0.129 | [-0.194, -0.064] | 0.031 | 1.000 |
| G11 macro-F1 | UNSW → CIC | full_fixed | net_base | +0.007 | [-0.033, +0.047] | 0.812 | 1.000 |
| G11 macro-F1 | UNSW → CIC | within_heavy | net_base | -0.027 | [-0.086, +0.032] | 0.281 | 1.000 |
| G11 macro-F1 | UNSW → CIC | cross_heavy | net_base | +0.002 | [-0.025, +0.029] | 0.875 | 1.000 |
| G11 macro-F1 | UNSW → CIC | adaptive | net_base | -0.037 | [-0.116, +0.042] | 0.281 | 1.000 |
| G11 macro-F1 | UNSW → CIC | gradnorm | net_base | +0.006 | [-0.054, +0.066] | 0.875 | 1.000 |
| G11 macro-F1 | UNSW → CIC | ablate_gen | net_base | +0.022 | [-0.033, +0.076] | 0.344 | 1.000 |
| G11 macro-F1 | UNSW → CIC | ablate_rob | net_base | -0.005 | [-0.045, +0.036] | 0.812 | 1.000 |
| G11 macro-F1 | UNSW → CIC | ablate_exp | net_base | +0.009 | [-0.078, +0.096] | 0.844 | 1.000 |
| G11 macro-F1 | UNSW → CIC | net_base_long | net_base | -0.090 | [-0.133, -0.047] | 0.031 | 1.000 |
| Longer training control | CIC → CIC | within_long | net_base_long | -0.001 | [-0.004, +0.002] | 0.562 | 0.562 |
| Longer training control | UNSW → UNSW | within_long | net_base_long | -0.005 | [-0.008, -0.003] | 0.031 | 0.125 |
| Longer training control | CIC → UNSW | within_long | net_base_long | +0.080 | [-0.011, +0.170] | 0.125 | 0.375 |
| Longer training control | UNSW → CIC | within_long | net_base_long | -0.039 | [-0.108, +0.030] | 0.250 | 0.500 |

The error-detection comparisons are in `results/xids/final/statistics.csv`.

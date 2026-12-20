# V9 Final Implementation Report

## Scientific Status Across Gaps 1–8

| Gap | Research Area | Status | Key Metric |
|---|---|---|---|
| 1 | Cross-domain generalisation | `addressed_negative_transfer` | Track A 0/36 gate passes; Track B datasets present: 0/3 |
| 2 | Three-signal risk fusion | `not_supported` | best_mean_gain=-14.12%, A3_V_collapsed=18 |
| 3 | Selective prediction | `not_supported` | rows=90, E3_mean_auto_recall=0.0026 |
| 4 | Measurement robustness (mild noise) | `passed_mild_noise` | bal_ci=0.0215, rec_ci=0.0430, fpr_ci=0.0455 |
| 5 | SHAP reliability | `not_supported` | additivity_fail=34/72 (max=0.0377), rand_fail=1/72 (max=0.5042), sep_pass=8/18, min_pairs=200 |
| 6 | Risk-triggered XAI cost | `supported_historical` | 82.18% mean SHAP saving (0.0 fidelity diff) |
| 7 | Leakage prevention | `supported` | 4-way 60/10/10/20 splits, 0 leakage violations |
| 8 | Feature semantic compatibility | `restricted_track_a` | 6 shared Track A features; Track B pending |

## Next External Dependency
- Track B datasets present in `Data_sets/`: **0/3** (`NF-UNSW-NB15-v2`, `NF-ToN-IoT-v2`, `NF-CSE-CIC-IDS2018-v2`).

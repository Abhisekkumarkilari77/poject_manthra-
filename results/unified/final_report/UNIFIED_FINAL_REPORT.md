# QACS_IDS_UNIFIED — Final Status Report

- Inventory: `{'inventory': 145, 'datasets': 9, 'historical_roots': 7}`
- Track selected: `a`

| Gap | Research Area | Status | Verified Metric |
|---|---|---|---|
| 1 | Cross-domain generalisation | `not_supported` | gate_passes=0/36 (0.0%) |
| 2 | Three-signal risk fusion | `not_supported` | mean_gain=-14.12%, req=10%, fusion_collapsed=0, A3_V_collapsed=18 |
| 3 | Selective prediction | `not_supported` | cov=0.80:max_fpr=93.5%(>10%:16/36); cov=0.95:max_fpr=65.2%(>15%:8/36) |
| 4 | Measurement robustness (mild noise) | `passed` | bal_ci=0.0215, rec_ci=0.0430, fpr_ci=0.0455 |
| 5 | SHAP reliability | `not_supported` | add_fail=34/72, rand_fail=1/72, sep_pass=8/18, min_pairs=200/500 |
| 6 | Risk-triggered XAI cost (historical) | `passed` | shap_mean=82.18%, min=12.22%, fid_diff=0.0000, p_holm_run18=1.144e-05 |
| 7 | Leakage prevention | `passed` | leakage_audits=27/27 passed, violations=0 |
| 8 | Feature semantic compatibility (3 original datasets) | `passed` | archives=4/4 present, F6 verified, 6 candidate mappings |

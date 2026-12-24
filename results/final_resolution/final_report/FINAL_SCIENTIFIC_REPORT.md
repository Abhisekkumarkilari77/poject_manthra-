# QACS-IDS — Final Scientific Resolution Report

- Seeds evaluated: `[11, 22, 42]`
- Original datasets: `CIC-IDS2017`, `UNSW-NB15`, `ToN-IoT`

| Gap | Name | Status | Key Metric |
|---|---|---|---|
| 1 | Cross-benchmark generalisation | `not_supported` | gate_passes=0/36 |
| 2 | Three-signal risk fusion | `not_supported` | A12_aurc=0.5945, D_only=0.5833, gain=-1.92%, collapsed=0 |
| 3 | Selective prediction | `not_supported` | P6_95_mean_fpr=0.0941, max_auto_recall_loss=0.0434 |
| 4 | Robustness (mild noise) | `passed` | bal_ci=0.0215, rec_ci=0.0430, fpr_ci=0.0455 |
| 5 | SHAP explanation stability | `not_supported` | path_dep_max_rmse=6.83e-14, min_pairs=200/500 |
| 6 | Risk-triggered XAI cost | `passed` | shap_saving=82.18%, fid_diff=0.0000, p_holm=1.144e-05 |
| 7 | Data leakage prevention | `passed` | audits=27/27, violations=0 |
| 8 | Feature semantic compatibility | `passed` | datasets=3/3, F6=6 features |

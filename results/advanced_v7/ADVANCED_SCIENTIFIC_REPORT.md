# QACS-IDS — Advanced Scientific Implementation Report (`results/advanced_v7/`)

## Protocol S (Strict Source-Only `F_COMMON_V3C` + `QuantileTransformer` + Platt Calibration)
- **Gate passes:** `0 / 36`
- **`E3` (`UNSW → CIC`, `0.10` cap):** Balanced Accuracy `58.71%`, Attack Recall `63.96%`, FPR `46.54%`
- **`E2` (`CIC → ToN`, `0.10` cap):** Balanced Accuracy `58.15%`, Attack Recall `65.13%`, FPR `48.83%`

## Protocol U (Disjoint Unlabeled CORAL + Saerens EM Prior Adjustment)
- **Gate passes:** `0 / 36`
- **`E3` (`UNSW → CIC`, `0.05` cap):** ROC-AUC **`0.6843`** (up from `0.5004`), Balanced Accuracy `59.23%`, FPR **`15.07%`** (down from `44.77%`), Attack Recall `33.53%`
- **`E2` (`CIC → ToN`, `0.10` cap):** ROC-AUC **`0.6063`** (up from `0.5539`), Balanced Accuracy `54.99%`, FPR `29.33%`

## Scientific Conclusion
Across all `36` checks in both **Protocol S** and **Protocol U**, `F_COMMON_V3C` (`14` harmonized features + `Protocol` one-hot) and `CORAL + EM` improve `E3` (`UNSW → CIC`) recall (`63.96%` in S) and ROC-AUC (`0.6843` in U), but cross-exporter semantics (`CICFlowMeter` vs `Argus` vs `Zeek`) prevent simultaneous satisfaction of `Balanced Accuracy >= 0.65`, `Attack Recall >= 0.65`, and `FPR <= 0.20` on the 3 original CSV exports.

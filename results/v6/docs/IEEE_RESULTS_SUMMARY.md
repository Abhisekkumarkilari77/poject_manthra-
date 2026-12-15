# IEEE Paper Ready Summary — QACS-IDS V6

- **Architecture & Isolation:** 200-tree class-balanced Random Forests with source-only isotonic calibration, `k`-NN domain distance (`k=5`), physical constraint validation, and risk-triggered `RFShap` (`0` leakage violations across `18` single-source and `9` LODO runs).
- **Transfer & LODO (Gap 1):** Cross-benchmark Macro-F1 drops `-29.75 pp` (`p_holm = 0.03125`). Two-source LODO improves `CIC-IDS2017` attack recall to `57.26%` (vs. `0.26%` `E3`, `39.65%` `E5`), while `UNSW` (`0.17%`) and `ToN-IoT` (`2.68%`) remain shift-limited.
- **Selective Prediction & Recall Protection (Gaps 2–3):** At `80%` coverage, `protect0.5` (`λ = 0.50`) preserves `12.21%` automatic attack recall (`100%` of ungated recall) and lowers accepted error from `58.32%` to `56.46%`.
- **Adversarial & SHAP Reliability (Gaps 4–5):** Across `43,200` black-box evasion rows (`216` configs), inspection blocks `74.5%` (`E1`) and `86.5%` (`E3`) of transfer attacks. Across `54,000` SHAP pairs (`72` cells), adversarial/cross-benchmark shifts drop SHAP cosine similarity by `-0.4275` and `-0.3248` (`p_raw = 0.0156`).
- **XAI Cost Savings (Gap 6):** Risk-triggered SHAP cuts mean SHAP runtime from `7.44s` to `1.48s` (`82.18%` paired saving) with `0.0` flagged fidelity loss and `100%` high-risk capture.

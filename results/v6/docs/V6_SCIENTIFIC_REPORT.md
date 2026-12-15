# QACS-IDS V6 — Complete Three-Benchmark Scientific Validation Report

**Date:** 2026-12-15  
**Scope:** Retrospective three-benchmark evaluation across `CIC-IDS2017`, `UNSW-NB15`, and `ToN-IoT` (`23` CRC-verified network CSVs). Prospective external-site confirmation remains explicitly pending (`independent_sites = 0`).

---

## 1. Gap 4 — Complete 6-Direction Robustness (`results/v6/gap4/`)
- Completed all `216` configurations (`6` directions × `3` seeds × `3` attacks × `4` budgets = `43,200` rows; `0` arithmetic errors, `0` budget overruns).
- At `budget = 250`, risk-based inspection blocks **`74.5%` (`E1` transfer)** and **`86.5%` (`E3` transfer)** of RF-evading flows, whereas `E2, E4, E5, E6` show `0.0%` inspection blocking (`rf_evasion = silent_evasion`) due to source-calibrated thresholds on those domains.

## 2. Gap 5 — Complete 6-Direction SHAP Reliability (`results/v6/gap5/`)
- Completed all `72` run×condition cells (`54,000` paired comparisons across `E1`–`E6` × `11, 22, 42`).
- Across all `6` directions, `valid_adversarial` reduces SHAP cosine similarity from `0.9883` (`small_noise`) to `0.5608` (`-0.4275`, `p_raw = 0.015625`), and `cross_benchmark` reduces it to `0.6635` (`-0.3248`, `p_raw = 0.015625`).

## 3. Gap 6 — Explanation Strategy & Coverage Audit (`results/v6/gap6/`)
- Audited all `90` strategy rows (`18` runs × `5` strategies including `no_explanation`).
- `risk_triggered_frozen` reduces mean SHAP compute time from `7.437s` (`always_on`) to `1.480s` with `100%` high-risk and inspection capture and `0.0` flagged fidelity difference (`p_holm = 1.14e-05` in V3 H6 tests), covering `19.63%` of all incorrect predictions on average.

## 4. Three-Signal Ablation (`results/v6/ablation/`)
- Evaluated all `9` methods (`U`, `D`, `V`, `UV`, `DV`, `UD`, `A7`, `margin`, `marginD`) across `810` rows.
- At `80%` coverage, `UV` (`0.5758` selective risk, `11.86%` accepted FPR) and `UD` (`0.5809` selective risk) outperform fixed `A7` (`0.5867` selective risk, `17.21%` FPR).

## 5. Three-Benchmark LODO Evaluation (`results/v6/lodo/`)
- `LODO_CIC` (`UNSW+ToN -> CIC`): **`57.26%`** attack recall (exceeding single-source `E3` `0.26%` and `E5` `39.65%`), `47.86%` FPR, `0.4781` Macro-F1.
- `LODO_UNSW` (`CIC+ToN -> UNSW`): `0.17%` attack recall, `0.32%` FPR, `0.3113` Macro-F1.
- `LODO_TON` (`CIC+UNSW -> ToN`): `2.68%` attack recall, `2.42%` FPR, `0.0605` Macro-F1.

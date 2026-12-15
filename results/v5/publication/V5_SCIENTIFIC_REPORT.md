# QACS-IDS V5 Scientific Validation Report (Gaps 1–3)

**Date:** 2026-12-15  
**Scope:** Full 6-direction (`E1`–`E6`) retrospective reassessment across `CIC-IDS2017`, `UNSW-NB15`, and `ToN-IoT` (`23` CRC-verified network CSVs), preserving V3, V4, and protected files.

---

## 1. Phase 1 — Calibration Fix & Baseline Replay (`baseline_replay.csv`, `mask_parity.csv`)

- Fixed the `calibrate_weights_and_tau(hard=..., correct=...)` argument-order guard via keyword-only `fit_policy()` in `results/v5/calibration.py`.
- All **`54 / 54` historical masks** (`6` directions × `3` seeds × `3` coverage levels) match bit-for-bit (`mask_parity.csv`: `identical = True` on all `54` rows).
- Attack accounting identity (`tp_accepted + inspected_attacks + fn_accepted == total_attacks`) holds across all `54` replay rows.

---

## 2. Phases 2 & 3 — Feature Sets (`F6`, `F11`) & Classifier Arms (`R0`–`R4`)

- **Features (`feature_contract.csv`):** Verified `F6` and `F11` (adding `packet_asymmetry`, `forward_packet_ratio`, `backward_packet_ratio`, `log_duration`, `log_total_packets`) across all 3 datasets; unverified byte counters and `CIC` protocol remain excluded from the cross-benchmark matrix.
- **Classifier Arms (`classifier_comparison.csv`, `90` evaluations):**
  - `R0` (historical balanced RF, `F6`): `12.21%` mean automatic recall at `9.71%` FPR.
  - `R1` (source recall-maximizing threshold at 5% source FPR cap, `F6`): isolates threshold selection without retraining.
  - `R3`/`R4` (HistGradientBoosting `F6`/`F11`): raises attack recall on several directions (e.g., `E1` `R4` seed 22 `+37.95 pp` recall, `E4` `R4` seed 11 `+29.02 pp`), **but** simultaneously inflates target FPR on `E3`/`E4` (`+14 pp` to `+66 pp` FPR), confirming the precision–FPR trade-off.

---

## 3. Phases 4 & 5 — Risk Signals & Recall-Protecting Referral (`policy_summary.csv`, `policy_deltas.csv`)

At matched `80%` coverage on `R0` (`policy_summary.csv`):
- **Ungated `R0` (`100%` coverage):** `12.21%` auto attack recall, `9.71%` FPR, `58.32%` error.
- **Corrected `A7` (`80%`):** `11.40%` auto attack recall, `11.91%` accepted FPR, `57.35%` accepted error.
- **`protect0.5` (`λ = 0.50`, `80%`):** Preserves **`12.21%`** auto attack recall (`100%` of ungated recall!) while reducing accepted error to **`56.46%`** at `11.87%` accepted FPR.
- **`margin` (`1 - |p - thr|`, `80%`):** Cuts accepted FPR to **`7.96%`** (`6.22%` overall auto FPR) with `9.42%` auto attack recall.

---

## 4. Phases 6 & 7 — Confirmation Status & Statistical Checks (`cohort_registry.csv`, `historical_verification.csv`)

- **Independent Confirmation (`cohort_registry.csv`):** All `4` registered cohorts (`unsw`, `ton`, `2` `cic` splits) are `historical` (`independent = False`, `authorized_confirmation = False`). Prospective external-site confirmation remains explicitly pending.
- **Historical Verification (`historical_verification.csv`):** Preserves `H1` (`p = 0.0625` two-sided on `n=6` direction pairs), `H2` (`p_holm >= 0.9375`), and `H3_corrected` (`p_holm >= 0.65625`).
- **Verification:** `results/v5/verify.py` verifies all `10` manifests, `54/54` masks, split disjointness, accounting identities, and generates all `3` figures under `results/v5/figures/`.

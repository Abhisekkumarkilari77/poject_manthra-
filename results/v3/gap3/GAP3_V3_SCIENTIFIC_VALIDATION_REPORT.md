# Gap 3 V3 — Complete Scientific Validation Report

**Date:** 2026-12-14  
**Scope:** `CIC-IDS2017` (`E3` target, `E1` source) and `UNSW-NB15` (`E1` target, `E3` source); `ToN-IoT` excluded.  
**Protected-file verification:** `164 / 164` protected files in `src/`, `scripts/`, `configs/`, `docs/`, `models/`, `tests/` verified unchanged (`results/v3/gap3/manifests/protected_files_verification.json`).

---

## 1. Phase 1 — Independent Data & Cohort Feasibility Audit

- **Within-run source isolation:** All 6 sealed Schema 2 runs (`E1_s{11,22,42}`, `E3_s{11,22,42}`) are `100%` row-disjoint and 6-feature-group-disjoint across `train`, `cal`, `sel`, and `fval` (`phase1/sealed_runs_audit.csv`).
- **Cross-seed & cross-direction reuse:** All 3 seeds within `E1` share the exact same `82,332` `UNSW_NB15_testing-set.csv` rows (`40,690` groups); all 3 seeds within `E3` share the exact same `200,000` `CIC-IDS2017.zip` rows (`112,371` groups, identical to `E1` source).
- **Archive-level unused data check (no ZIP extraction):**
  - `CIC-IDS2017.zip`: `2,830,743` total rows → `2,726,174` rows unused, **but** drawn from the same 8 capture days (`Monday`–`Friday`) already sampled in `E1`/`E3`.
  - `UNSW-NB15.zip`: `UNSW_NB15_testing-set.csv` (`82,332`) is `100%` exhausted; `UNSW-NB15_1..4.csv` (`2,540,047` rows) have `2,317,972` unused rows, **but** come from the same 2 capture sessions (`22-1-2015`, `17-2-2015`).
- **Blocker conclusion:** Truly independent external capture cohorts are **unavailable** in the existing 2 archives (`independent_cohorts_n = 1` per direction).

---

## 2. Phase 2 — Risk Calibration Comparison (Source-Only Fitting)

Evaluated on `source_fval` (`phase2/calibration_comparison.csv`) and frozen prior to target scoring (`phase2/frozen_calibrators.json`):
- **E1 (`cic -> unsw`):** `logistic_group` achieved the lowest `source_fval` AURC (`0.0097–0.0121` vs `0.0107–0.0142` for `qacs_original`) and lowest target AURC (`0.4215` vs `0.4260` `qacs_original`, `0.4840` `confidence`).
- **E3 (`unsw -> cic`):** `isotonic_group_class` achieved the lowest `source_fval` AURC (`0.2075–0.2569`), **but** collapsed to coarse tied bins on shifted CIC traffic (`98.72%` coverage at all cutoffs), whereas `qacs_original` (`0.2764`) and `logistic_group` (`0.2821`) preserved ranking resolution (`phase3/aurc_comparison.csv`).

---

## 3. Phase 3 — Coverage Control Protocols (`70%, 80%, 90%`)

All acceptance masks saved deterministically under `results/v3/gap3/acceptance_masks/*.npz` (`phase3/coverage_control_results.csv`):
- **Protocol A (Frozen Source Cutoffs):** `logistic_group` improved zero-shot target coverage at 80% over `qacs_original_group` (`E1`: `51.82%` vs `41.48%`; `E3`: `60.52%` vs `56.74%`), though distribution shift still prevents hitting exact `70–90%` counts.
- **Protocol B (Deterministic Fixed-Coverage Ranking):** `18/18` configurations hit exact $\lfloor N \times c/100 \rfloor$ counts.
- **Protocol C (Unlabeled Target-Adaptive Quantile Calibration):** Using **only unlabeled target risk scores** (no target labels), `qacs_original` and `logistic_group` hit `70.0%`, `80.0%`, and `90.0%` target coverage cleanly.

---

## 4. Phase 4 — Root Cause of `0.41%` E3 Attack Recall

Root-cause diagnostics (`phase4/e3_root_cause_diagnostics.csv`) establish that the `0.41%` E3 attack recall is caused by **classifier transfer + extreme source-FPR threshold**, not by the selective gate:
1. **Class-prior & threshold mismatch:** `E3` source (`UNSW`) is **`68.06%` attacks** vs `19.71%` on `CIC`. Enforcing a 5% source FPR cap pushed the frozen decision threshold to **`0.97` (seeds 11, 22) and `0.95` (seed 42)**.
2. **Probability inversion under shift:** On `E3` target (`CIC`), calibrated $P(\text{attack})$ averages `0.487–0.552` on attacks vs `0.566–0.634` on benign flows. While `57.7%–73.0%` of attacks exceed `0.50`, only **`0.12%–0.51%`** clear `0.95–0.97`.
3. **Attack-aware selective metrics at 80% fixed coverage (`qacs_original`):**
   - `E1`: `accepted_attack_recall = 16.84%`, `overall_auto_attack_recall = 14.37%`, `attack_escape_rate = 68.79%`.
   - `E3`: `accepted_attack_recall = 0.41%`, `overall_auto_attack_recall = 0.26%`, `attack_escape_rate = 58.65%` (with `worst_group_risk = 1.0`).
4. **Proposed Separate Retraining Plan (Not Executed):** Train a source-prior-adjusted classifier (or cost-sensitive threshold / unsupervised domain-adapted model in a separate experiment) after verifying shared byte/protocol features on a non-overlapping holdout.

---

## 5. Phase 5 — Independent H3 Statistical Evaluation

- **Preserved Original H3 (`results/tables/hypotheses_outcome.csv`):** Preserved unchanged (`inconclusive (insufficient pairs)`).
- **V3 Group-Clustered Paired Bootstrap (`phase5/independent_h3_results.csv`):** Across all `72` Holm-corrected contrasts (`2` directions × `3` levels × `3` candidates × `2` baselines × `2` endpoints), **`0 / 72`** achieved `p_holm < 0.05` (minimum `p_holm = 0.072`), and `independent_cohorts_n = 1` per direction.
- **Final H3 Scientific Classification:** **`inconclusive`** (scientifically evaluated and documented; not supported as an independent generalisation claim due to lack of independent external capture cohorts and E3 base-model recall collapse).

---

## 6. Final Verification Summary

| Task / Phase | Status | Key Result / Limitation |
|---|---|---|
| Phase 1 — Independent Cohort Audit | **Completed** | `0` independent external capture cohorts available in `CIC`/`UNSW` (`E1` & `E3` target sets exhausted; `ToN-IoT` excluded) |
| Phase 2 — Group-Balanced & Class-Conditional Calibration | **Completed** | `logistic_group` improves `E1` target AURC (`0.4215` vs `0.4260`); `isotonic_group_class` overfits `E3` into flat bins |
| Phase 3 — Coverage Control (Protocols A, B, C) | **Completed** | `18/18` exact fixed-coverage masks saved; Protocol C hits exact `70/80/90%` without target labels |
| Phase 4 — Attack-Aware Root-Cause Analysis | **Completed** | Root cause proven: `0.95–0.97` threshold + `E3` probability inversion leaves `0.12%–0.51%` attacks above cutoff |
| Phase 5 — Independent H3 Evaluation | **Completed** | **H3 = `inconclusive`** (`0/72` Holm-significant contrasts; `independent_cohorts_n = 1` per direction) |
| Phase 6 — Unit Tests & Protected-File Integrity | **Completed** | All V3 & existing unit tests pass; `164/164` protected files unchanged |

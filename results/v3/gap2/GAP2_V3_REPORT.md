# Gap 2 V3 — 6-Direction Risk Fusion Ablation Report

**Scope:** All `18` `200`-tree runs (`E1`–`E6` × seeds `11, 22, 42`) across `A1_U_only`–`A7_U_D_V` + `logistic_group` in three modes: `source_calibrated_coverage`, `matched_fixed_coverage`, and `unlabeled_target_quantile`, plus full-curve `AURC` / `E-AURC`.  
**Protected files:** `164/164` unchanged (`manifests/protected_files_verification.json`).

## Key Findings (`tables/h2_statistical_results.csv`)
- **Full-curve AURC (`n = 6` direction means):** Both `A7_U_D_V` (`+1.53 pp` lower AURC, `p_raw = 0.03125`) and `logistic_group` (`+1.53 pp` lower AURC, `p_raw = 0.015625`) improve over `A1_U_only`.
- **Matched fixed coverage (`80%`, `n = 18` runs):** `logistic_group` reduces selective risk vs `A1_U_only` (`p_raw = 0.0091`).
- **Holm-corrected & `A2_D_only` contrasts:** After 28-test Holm-Bonferroni correction (`p_holm >= 0.255`), and against `A2_D_only`, **`H2` remains `not supported`** (because `V = 0` on all valid 6-feature rows and domain score `D` alone is competitive under severe cross-benchmark shift).

# Gap 3 V3 Extension — 6-Direction Coverage Control & Separate `E3-HGB` Study

**Scope:** Extended Gap 3 V3 (`Protocols A, B, C` at `70%, 80%, 90%`) to `E2, E4, E5, E6` (`ToN-IoT` unblocked), combined with `E1`/`E3` (`18` runs total), plus a separate source-only `E3_HGB_balanced` base-model study (`tables/retrained_e3_selective.csv`).  
**Protected files:** `164/164` unchanged (`manifests/protected_files_verification.json`).

## Key Findings
1. **6-Direction `H3` (`tables/h3_6dir_results.csv`):** Across all `6` directions (`72` Holm-corrected contrasts), `qacs_original` shows raw selective-risk & FPR reductions vs `random` and `confidence` (e.g., `80%` `Protocol B` FPR vs `confidence`: `-2.02 pp`, `p_raw = 0.0469` across 6 directions / `0.0024` across 18 runs), but none survive 72-test Holm correction (`min p_holm = 0.171`), keeping **`H3: inconclusive`**.
2. **Separate `E3_HGB_balanced` Study (`tables/retrained_e3_selective.csv`):** Replacing the `100/200`-tree RF with class-balanced `HistGradientBoosting` on `E3` (`unsw -> cic`) increases `accepted_attack_recall` at `80%` coverage from `0.41%` to **`2.33%` (seed 11), `9.95%` (seed 22), and `16.94%` (seed 42)**, at the cost of higher accepted FPR (`18.8%–31.3%`) under severe UNSW→CIC shift.

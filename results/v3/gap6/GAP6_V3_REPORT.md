# Gap 6 V3 — 6-Direction Risk-Triggered XAI & Decoupled `tau_e` Report

**Scope:** All `18` `200`-tree runs (`E1`–`E6` × seeds `11, 22, 42`), `200` flows per run (`3,600` flow evaluations), randomized strategy order, `RFShap` (`max_bg=50`).  
**Protected files:** `164/164` unchanged (`manifests/protected_files_verification.json`).

## Key Findings (`tables/h6_statistical_results.csv`)
- **`risk_triggered_frozen` (vs `always_on`):**
  - Mean SHAP time saving: **`82.18%`** (min **`12.22%`** across all 18 runs)
  - Mean total latency saving: **`81.83%`** (min **`12.06%`** across all 18 runs)
  - Flagged deletion-fidelity difference: **`0.0`** (`<= 1e-8`)
  - Paired Wilcoxon: `p_dir_6 = 0.015625`, `p_holm_run18 = 1.144e-05`
  - **`meets_10pct_all_runs = True`** → **`H6` is SUPPORTED** across all 6 directions.
- **`risk_triggered_adaptive_q80` (unlabeled target-quantile `80%` coverage + `20%` top-risk `tau_e`):**
  - Mean SHAP saving **`93.45%`** (min `74.57%`), mean latency saving **`93.07%`** (min `74.21%`), `p_holm_run18 = 1.144e-05`.

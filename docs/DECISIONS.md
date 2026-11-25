# Methodological Decisions Log (`DECISIONS.md`)

1. **Common Feature Space (Gap 8):**
   - Primitive flow features are harmonised into identical units and semantics (`flow_duration_s` in seconds, directional packet/byte counts, mapped protocol).
   - Resolve common features per source-target pair, not across the entire three-dataset set. This retains verified packet counts for CIC-IDS2017↔UNSW-NB15 while excluding unverified ToN-IoT packet counts.
   - Legacy derived features (`total_packets`, `total_bytes`, `packet_rate`, `byte_rate`, `fwd_bwd_pkt_ratio`) are recomputed from harmonised primitives using identical formulas across all datasets.
   - The controlled `extended` feature set adds packet asymmetry, forward/backward packet ratios, and log-transformed duration/counts. Zero-total ratios remain missing for source-fitted imputation; non-finite values are converted to missing. Feature definitions and units are recorded in `configs/feature_mapping.yaml`.
   - Features marked `needs_verification` or `incompatible` in `configs/feature_mapping.yaml` are excluded from runs until verified against the raw dataset documentation and files.
   - Fit and save a separate source pipeline for each directed pair so incompatible pair-specific columns cannot share a model artifact.
2. **Source-Only Calibration (Gap 7):**
   - All preprocessing (median imputation, `RobustScaler`, `OrdinalEncoder`), classifier fitting, probability calibration (`IsotonicRegression` or Platt scaling), domain unfamiliarity reference sets & quantile scaling, risk weights (`wu, wd, wv`), selective threshold `tau`, and explanation trigger `tau_e` are fit exclusively on `source_train` / `source_val`.
   - Any calibration attempt on `target_test` raises `LeakageError`.
   - Select the classifier threshold by source-validation Macro-F1 under the configured 5% source-validation FPR cap. Target threshold sweeps are diagnostic only.
   - E1 class-weight candidates are selected on CIC validation only, maximizing Macro-F1 subject to a predeclared 5% validation FPR cap; only the selected frozen candidate is evaluated on UNSW.
   - For UNSW-NB15, use the official training-set CSV only when UNSW is the source, and the official testing-set CSV only when it is the target. Group identical harmonised feature rows so duplicate observations cannot cross source partitions.
3. **Domain Unfamiliarity Calibration Caution:**
   - On clean in-domain `source_val`, `D(x)` can appear flat, pushing `wd -> 0`. Where configured (`shift_validation: true`), a source-internal shift validation split (e.g., holding out one source attack family or temporal block from `source_train` into `source_val`) can be used strictly within the source dataset to calibrate `wd` without touching the target domain.
   - When group-aware splitting is active, do not move individual attack-category rows across partitions; this would violate group isolation.
4. **Adversarial Perturbation Validity (Gap 4):**
   - Perturbations modify only `CONTROLLABLE` features, recompute derived rates/totals, and undergo `ConstraintValidator` checking before target evaluation. Valid and invalid perturbation counts are logged separately.
5. **Synthetic Smoke Mode:**
   - A synthetic multi-domain generator (`src/data/synthetic.py`) is provided solely for CI/testing and rapid pipeline verification when real multi-GB dataset ZIPs are not yet placed in `Data_sets/`. Synthetic outputs are explicitly tagged and never mixed with real benchmark results.

# QACS-IDS — Final Consolidated Research Gap Report

## 1. Executive Summary (Strict Scientific Classification)

**Gap 6 is filled for the 18 frozen CSV models; no other gap is fully filled.** Classifications updated on 24 December 2026 to match the [completion matrix](final_gap_resolution_v9/FINAL_GAP_COMPLETION_MATRIX.csv) and the [Gap 4 and 6 results](phase_4_6/REPORT.md).

| Gap | Research Area | Final Classification | Evidence Summary |
|---|---|---|---|
| **Gap 1** | Cross-Benchmark Generalization | **Failed (Operational `0/36` on CSVs) / `H1` Supported / Blocked for Full Cross-Dataset PCAP** | Track A CSV (`0/36`), Proposed CSV (`0/36`), matched byte units (`0/36`, [report](gap1_bytes/REPORT.md)), Track B v3 (`0/36`, `mean_bal_acc = 51.95%`, best `E5 s11 = 77.9%`). Uniform `NFStream` `CIC-IDS2017` 5-day cross-day (`2,086,291` mapped flows): **`2/6` passes** (`mean_bal_acc = 65.07%`, `mean_fpr = 10.86%`). Cross-dataset PCAPs `E1/E3` blocked (`UNSW-NB15.zip` truncated); `E2/E4/E5/E6` blocked (`ToN-IoT` PCAPs missing). |
| **Gap 2** | Three-Signal Risk Fusion | **Failed (`not_filled`)** | Track A `R10` (`0.5662`), `R8` (`0.5750`), `JCRS-V1` (`0.6357`), Track B v3 (`0.4407` vs `0.3645` control) — all below the `>= 10%` CI lower bound vs. best single signal. On Uniform `CIC-IDS2017` cross-day, `aurc_fusion = 0.0838` beat all 3 single signals (`aurc_d = 0.0862`, `aurc_vpca = 0.0944`, `aurc_u = 0.3264`). |
| **Gap 3** | Selective Prediction | **Failed (`not_filled`)** | On Track A CSVs, `results/proposed_gaps/gap3_bounds.csv` proved **`1/18` (`80%`) and `3/18` (`95%`) runs are mathematically infeasible** even with an oracle policy. On Uniform `CIC-IDS2017` cross-day, accepted FPR dropped to **`5.95%`** at `95.67%–95.89%` coverage. |
| **Gap 4** | Measurement Robustness | **Partially Filled** | 18 frozen CSV models within `5` points: duration noise `18/18`, packet noise `9/18`, combined `16/18`; clean attack recall `>= 50%` in only `1/18`. Track B `E5 s42` lost `6.82` recall points. |
| **Gap 5** | SHAP Explanation Reliability | **Partially Filled (`3/4` criteria pass)** | `500/500` pairs (`18/18`), path-dependent TreeSHAP RMSE `<= 5.18e-14` (`<= 0.001`), randomization cosine `<= 0.3124` (`<= 0.50`). Correctness separation `>= 0.05`: `5/18` (Track A), `9/18` (Track B v3), `0/3` (Uniform `CIC-IDS2017` cross-day, RMSE `2.54e-16`). |
| **Gap 6** | XAI Computational Cost | **Filled (18 frozen CSV models)** | Every run saves `>= 10%` (min `15.8%`, mean `60.8%`) with identical SHAP values, using reuse and a source-recalibrated trigger. Track B (`56.10%`) and uniform `CIC-IDS2017` (`73.36%`) were not re-run. |
| **Gap 7** | Data Leakage Prevention | **Partially Filled** | Retrospective audit only, with no untouched target cohort. `0` recorded leakage violations across group-disjoint and capture-disjoint splits in all tracks. |
| **Gap 8** | Semantic Feature Compatibility | **Partially Filled / Blocked for Full `E1–E6` PCAP** | `F6` audited (`H1` proven); `F_UNIFORM_V1` (`37` `NFStream` cols) extracted for all 5 `CIC-IDS2017` days (`2,221,016` flows); `UNSW-NB15.zip` truncated; `ToN-IoT` PCAPs missing. |

## 2. Artifact Locations
- **Track A CSV & JCRS-V1:** `results/joint_gap23_v1/`, `results/proposed_gaps/`, `results/hybrid_gaps/`
- **Track A Uniform `CIC-IDS2017` PCAP (`Monday`–`Friday`):** `results/uniform_resolution/cic_crossday_summary.json`, `results/uniform_resolution/mapping_audit.json`, `results/uniform_resolution/manifests/capture_manifest.json`
- **Track B (`NetFlow v3`):** `results/track_b_v3/registered_gates.json`

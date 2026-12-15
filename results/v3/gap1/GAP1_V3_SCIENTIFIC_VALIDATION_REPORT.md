# Gap 1 V3 — Full 6-Direction Cross-Benchmark Scientific Validation

**Date:** 2026-12-14  
**Scope:** All 6 directed cross-benchmark pairs (`E1`–`E6`) across `CIC-IDS2017`, `UNSW-NB15`, and `ToN-IoT` (`23` CRC-verified CSV members in `Data_sets/ToN-IoT-Processed-Network.zip`), `200`-tree Random Forest, `6`-feature shared space, seeds `11, 22, 42`.  
**Protected-file verification:** `164 / 164` protected files unchanged (`manifests/protected_files_verification.json`).

---

## 1. Archive & Semantic Verification (`ToN-IoT`)

- `validation_cli --config results/v3/gap1/network_only.yaml --all --archive-only`: `cic` (`crc_passed`, 8 CSVs), `unsw` (`stream_listing_passed`, 2 CSVs), `ton` (`crc_passed`, 23 CSVs).
- Bounded scan (`ton_quality.json`): `22,339,021` total rows scanned, `200,000` sampled (`192,793` attacks / `7,207` benign; `0` NaN/Inf in `duration`, `src_pkts`, `dst_pkts`).
- `feature_mapping_v3.yaml` verified all `6` shared features across `[cic, unsw, ton]`: `flow_duration_s`, `fwd_packets`, `bwd_packets`, `total_packets`, `packet_rate`, `fwd_bwd_pkt_ratio`.

---

## 2. Full 6-Direction Results (`tables/gap1_6dir_summary.csv`)

| Experiment | Direction | Accuracy | Macro-F1 | Attack Recall | FPR | ROC-AUC | Leakage |
|---|---|---:|---:|---:|---:|---:|---|
| **E1** | `cic -> unsw` | `51.76%` | `0.4485` | `15.14%` | `3.37%` | `0.7013` | `0` violations |
| **E2** | `cic -> ton` | `10.49%` | `0.1039` | `7.18%` | `1.04%` | `0.5720` | `0` violations |
| **E3** | `unsw -> cic` | `76.21%` | `0.4346` | `0.26%` | `5.14%` | `0.4202` | `0` violations |
| **E4** | `unsw -> ton` | `3.82%` | `0.0372` | `0.31%` | `2.22%` | `0.3543` | `0` violations |
| **E5** | `ton -> cic` | `64.84%` | `0.5316` | `39.65%` | `28.95%` | `0.5493` | `0` violations |
| **E6** | `ton -> unsw` | `42.97%` | `0.3608` | `10.74%` | `17.53%` | `0.3444` | `0` violations |

---

## 3. `H1` Statistical Conclusion (`tables/h1_6dir_statistical_results.csv`)

- **Direction-level paired Wilcoxon (`n = 6` directed pairs vs. within-domain source holdouts):**
  - Mean Within-Domain Macro-F1: `0.6169`
  - Mean Cross-Benchmark Macro-F1: `0.3194`
  - Mean Drop: **`-0.2975` (`-29.75 pp`)**, `W = 1.0`, **`p_raw = 0.03125`**, **`p_holm = 0.03125`** → **Significant (`p < 0.05`)**.
- **Exploratory seed-level paired Wilcoxon (`n = 18` runs):** `mean_diff = -0.3011`, **`p_holm = 0.001045`** → **Significant**.
- **Verdict:** **`H1` is SUPPORTED** across all `6/6` directed cross-benchmark pairs (`CIC-IDS2017`, `UNSW-NB15`, `ToN-IoT`).

# FINAL PROJECT AUDIT — QACS-IDS

**Audit Date:** 2026-12-15  
**Scope:** Independent verification of V6 three-benchmark retrospective evaluation (`CIC-IDS2017`, `UNSW-NB15`, `ToN-IoT`).

---

## 1. Verification Checklist

| Verification Item | Expected Outcome | Verified Status |
|---|---|---|
| Datasets | `3 / 3` (`cic`, `unsw`, `ton` 23 network CSVs) | **PASS (`3 / 3`)** |
| Cross-dataset directions | `6 / 6` (`E1`–`E6`) | **PASS (`6 / 6`)** |
| Single-source experimental runs | `18 / 18` (`6` directions × `3` seeds) | **PASS (`18 / 18`)** |
| LODO experimental runs | `9 / 9` (`3` LODO targets × `3` seeds) | **PASS (`9 / 9`, `len=9`)** |
| Research gaps evaluated | `8 / 8` (`Gaps 1–8` in completion matrix) | **PASS (`8 / 8`)** |
| Data leakage | None detected (`source_only_training_and_calibration = True`) | **PASS (`0` violations)** |
| Model checkpoint integrity | Verified (`18/18` 200-tree RFs + `9/9` LODO RFs) | **PASS** |
| Statistical calculations | Verified (Wilcoxon + Holm + 2000-rep bootstrap) | **PASS** |
| Protected historical files | Unchanged (`164 / 164`) | **PASS (`protected_files_unchanged = True`)** |
| Fabricated results | Zero (`confirmation_lock status = pending`, `independent_sites = 0`) | **PASS (`0` fabricated)** |
| Unit & regression tests | All required tests pass | **PASS (`267` pytest passed, `5` V6 unittest passed)** |

---

## 2. Step 2 — Best-Performing Model Selection (Source-Validation & Multi-Metric Trade-off)

| Arm | Mean Source F1 | Target Macro-F1 | Target Attack Recall | Target FPR | Target Precision | Accuracy | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| `R0` | 0.6169 | 0.3194 | 0.1221 | 0.0971 | 0.5602 | 0.4168 | 0.5086 |
| `R1` | 0.6252 | 0.3184 | 0.1259 | 0.1041 | 0.5620 | 0.4130 | 0.5086 |
| `R2` | 0.6263 | 0.3209 | 0.1301 | 0.1134 | 0.5424 | 0.4129 | 0.5149 |
| `R3` | 0.6891 | 0.3419 | 0.2421 | 0.3067 | 0.5501 | 0.4033 | 0.5403 |
| `R4` | 0.6682 | 0.3528 | 0.2562 | 0.2933 | 0.5628 | 0.4045 | 0.5279 |

- **Selected Balanced Operational Configuration:** **`R0` (200-tree Balanced Random Forest, `F6`) + `protect0.5` (`λ = 0.50` at `80%` coverage)** — preserves **`12.21%`** automatic attack recall (`100%` of ungated recall) while reducing accepted error from `58.32%` to `56.46%` without inflating cross-domain FPR.
- **Note on `R3`/`R4` (HistGradientBoosting):** Increases target recall on several directions (`E1`, `E4`) but inflates `E3`/`E4` FPR (`+14 pp` to `+66 pp`), making `R0 + protect0.5` safer under operational FPR constraints.

---

## 3. Step 4 — Lightweight Performance Benchmark (`E1` seed=11, `2,000` flows)

| Metric | Baseline 200-Tree RF | Complete QACS-IDS (Risk-Triggered) |
|---|---:|---:|
| Model size (MB) | 45.37 MB | 49.44 MB |
| Training time (40k rows, s) | 5.09 s | 5.09 s |
| Inference latency (ms / flow) | 0.0204 ms | 0.0296 ms |
| Throughput (flows / sec) | 48915.9 | 33774.1 |
| Peak RAM usage (MB) | 454.8 MB | 455.2 MB |
| CPU utilization (%) | 66.5% | 100.8% |
| SHAP latency (ms / flow over 200) | 192.25 ms | 117.81 ms |
| Risk engine overhead (%) | 0.0% | 44.83% |
| Explanation computation savings (%) | 0.0% | **38.72%** (and **82.18%** mean paired saving across all 18 runs) |

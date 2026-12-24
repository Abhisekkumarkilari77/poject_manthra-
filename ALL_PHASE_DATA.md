# ALL_PHASE_DATA.md — Complete Research & Engineering Phase Documentation

**Project:** Extended QACS-IDS (*Quality-Aware Cross-Benchmark Selective Intrusion Detection System*)  
**Repository Root:** `d:\final_year_sample`  

**Git Commit:** `4a34f06` (`origin/main`)  

**Environment (Recorded in `results/runs/
gap_evidence_meta.json`):** Python `3.11.9`, scikit-learn `1.9.1`, NumPy `2.0.2`, Pandas `3.1.1`  

**Current Execution Priority:** Complete and validate **Gaps 2–8** first (`E1`, `E3`). **Do not execute** `E2, E4, E5, E6` until the truncated ToN-IoT archive is replaced.

## Table of Contents
- [0. Simple Beginner-Friendly Guide (Start Here)](#0-simple-beginner-friendly-guide-start-here)
- [1. Research Pipeline Architecture & Phase Relationships](#1-research-pipeline-architecture--phase-relationships)
- [2. Complete Research Phase-by-Phase Documentation (Phases 1–14)](#2-complete-research-phase-by-phase-documentation-phases-114)
- [3. Detailed Bug & Root-Cause Register](#3-detailed-bug--root-cause-register)
- [4. Detailed Research Gap Status (Gaps 1–8)](#4-detailed-research-gap-status-gaps-18)
- [5. Implementation Roadmap Status (Phases 1–8)](#5-implementation-roadmap-status-phases-18)
- [6. Experiment Completion & Metrics Matrix (`E1`–`E6`, `E1-FE2`, `E1-CW`)](#6-experiment-completion--metrics-matrix-e1e6-e1-fe2-e1-cw-within_e1-within_e3)
- [7. Final Consolidated Status & Prioritized Action Plan](#7-final-consolidated-status--prioritized-action-plan)
- [8. Latest Verification Run Log (`2026-12-10`)](#8-latest-verification-run-log-2026-12-10)
- [9. Artifact & Output Inventory + Final Validation Checklist](#9-artifact--output-inventory--final-validation-checklist)

---

## 0. Simple Beginner-Friendly Guide (Start Here)

> This section explains the entire project in plain, simple language so that anyone — even without prior knowledge of this codebase — can understand what is happening, why each part exists, what tools are used, and where things stand right now.

### 0.1 What Is This Project About? (In Simple Words)
- **The Problem:** An AI Intrusion Detection System (IDS) trained on one computer network (**Dataset A**, e.g., `CIC-IDS2017`) gets **99.5% accuracy** on Dataset A. When you take that same AI and test it on a completely different network (**Dataset B**, e.g., `UNSW-NB15`) without retraining, accuracy drops to **~50%–55%** and it misses **78%–88%** of real cyberattacks.
- **Why?** Different networks use different capture tools, units, traffic speeds, and attack types. Standard AI models still guess blindly with high confidence even when they are wrong.
- **Our Solution (Extended QACS-IDS):** Instead of forcing the AI to guess on every packet, QACS-IDS checks **three safety signals** on every incoming network flow:
  1. **Uncertainty $U(x)$:** *"Is the model unsure (near 50/50)?"*
  2. **Domain Unfamiliarity $D(x)$:** *"Does this traffic look completely different from what I trained on?"*
  3. **Constraint Validity $V(x)$:** *"Does this flow violate basic physical network rules (like negative duration or negative packet count)?"*
- **Smart Decision:** If the combined risk $R(x)$ is low and valid, QACS-IDS **Accepts** the AI's prediction. If $R(x)$ is high or invalid, it **Abstains / Flags for Inspect** and **runs SHAP** (an AI explanation tool) *only* on those suspicious flows — saving 33%–56% of compute time while explaining 100% of flagged alerts.

### 0.2 Key Terms & Concepts Explained Simply

| Term | Simple Meaning |
|---|---|
| **Zero-Shot Cross-Benchmark (`E1`–`E6`)** | Train on Dataset X, test on Dataset Y **without ever seeing Dataset Y during training**. (`E1`: CIC→UNSW, `E2`: CIC→ToN, `E3`: UNSW→CIC, `E4`: UNSW→ToN, `E5`: ToN→CIC, `E6`: ToN→UNSW). |
| **Data Leakage (Gap 7)** | Accidentally letting test data (or duplicate rows) peek into training, scaling, or threshold tuning. QACS-IDS blocks this with `FrozenPipeline` and `DataSplit` role checks. |
| **Semantic Feature Mapping (Gap 8)** | Making sure "duration" in Dataset A (microseconds) and Dataset B (seconds) are converted to the exact same units before comparing. |
| **Selective Prediction (Gap 3)** | Giving the AI an **"I'm not sure — Inspect this"** option instead of making a risky guess. |
| **Black-Box Attacks (Gap 4)** | Simulating an attacker who tweaks flow features (like packet count) within a strict query limit (`25, 50, 100, 250` tries) to evade detection without breaking network rules. |
| **SHAP Reliability & Triggered XAI (Gaps 5 & 6)** | Testing whether AI explanations stay consistent under noise/attacks, and running SHAP only when risk is high (`R(x) > tau_e`) instead of on every flow. |
| **PSI & KS Shift** | Numbers measuring how much Dataset B's traffic differs from Dataset A (higher = bigger mismatch). |

### 0.3 Datasets & Technology Stack at a Glance

| Category | Item | Simple Purpose |
|---|---|---|
| **Datasets** | `CIC-IDS2017` (235 MB ZIP), `UNSW-NB15` (20.6 GB ZIP), `ToN-IoT` (21.5 GB ZIP — **truncated/blocked**) | Real-world network traffic benchmarks (plus in-memory `synthetic.py` for fast testing). |
| **Data Streaming** | `stream-unzip`, `bsdtar`/`tar`, `pandas`, `numpy` | Reads 20+ GB ZIPs in chunks without extracting them to disk. |
| **ML & DL Models** | `scikit-learn` (RandomForest, ExtraTrees, HistGradientBoosting, k-NN), `PyTorch` (MLP, Autoencoder, FGSM attack) | Trains classifiers, domain-unfamiliarity scorers, and adversarial surrogates. |
| **Explainability & Stats** | `shap` (TreeExplainer), `scipy`, `statsmodels`, `psutil` | Computes feature explanations, Wilcoxon/Holm statistical tests, and live memory usage. |
| **Visualization & Testing** | `matplotlib`, `seaborn`, `pytest`, `Jupyter / Google Colab` | Generates PNG graphs, runs 151+ automated tests, and runs in [notebooks/QACS_IDS_Colab_and_Jupyter.ipynb](notebooks/QACS_IDS_Colab_and_Jupyter.ipynb). |

### 0.4 All 8 Research Gaps Explained Simply

1. **Gap 1 — Cross-Benchmark Generalisation (*Partial: 2/6 filled*):**
   - *Problem:* Most IDS papers only train and test on the same dataset, hiding how badly models fail on unseen networks.
   - *Solution:* Zero-shot evaluation across 6 directed pairs (`E1`–`E6`) using CIC-IDS2017, UNSW-NB15, and ToN-IoT.
   - *Status:* `E1` (`cic->unsw`) & `E3` (`unsw->cic`) are complete across 3 seeds; `E2, E4, E5, E6` are blocked by the truncated ToN-IoT archive.
2. **Gap 2 — Three-Signal Risk Engine (*Filled for E1/E3*):**
   - *Problem:* Confidence scores alone miss unfamiliar out-of-distribution traffic and physically impossible flows.
   - *Solution:* Combines Uncertainty $U(x)$, Domain Unfamiliarity $D(x)$ (5-NN/Autoencoder), and Constraint Validity $V(x)$ into $R(x) = w_u U + w_d D + w_v V$ (ablations `A1`–`A7`).
   - *Status:* Complete across `E1` & `E3` (`210` ablation rows); on `E1`, `A7_U_D_V` (`0.3384`) beats every single signal.
3. **Gap 3 — False-Alarm-Aware Selective Prediction (*Filled for E1/E3*):**
   - *Problem:* Deploying an IDS at low transfer accuracy causes either missed attacks or overwhelming false alarms.
   - *Solution:* Abstains (`Inspect`) when $R(x) > \tau$ or `hard_invalid`, accepting only low-risk predictions (`Accept`).
   - *Status:* Complete (`54` rows); on `E1`, cuts accepted FPR to `0.91%` at `55.26%` coverage.
4. **Gap 4 — Query-Limited Black-Box Robustness (*Filled for E1/E3*):**
   - *Problem:* Unrestricted adversarial attacks ignore query limits and create impossible network packets.
   - *Solution:* Evaluates `transfer`, `score`, and `label` attacks under strict `QueryBudget` (`25, 50, 100, 250`) and `ConstraintValidator` checks (`200` flows/config).
   - *Status:* All `72/72` `E1`/`E3` configs executed (`E1` `100%` valid perturbations; `E3` `0%` due to Bug **B1**).
5. **Gap 5 — SHAP Reliability Monitoring (*Partial: 21/24 filled*):**
   - *Problem:* Post-hoc SHAP explanations can flip or degrade under domain shift and adversarial noise.
   - *Solution:* Measures 4D SHAP reliability (stability, consistency, deletion fidelity) across `clean_source`, `small_noise`, `cross_benchmark`, and `valid_adversarial` (`>=100` matched pairs).
   - *Status:* `E1` is complete (all 4 conditions); `E3` is missing `valid_adversarial` (`0` pairs) due to Bug **B1** (`protocol=null`).
6. **Gap 6 — Risk-Triggered Explanation Latency (*Filled for E1/E3*):**
   - *Problem:* Running SHAP on every network flow is too slow for real-time IDS throughput.
   - *Solution:* Triggers TreeSHAP only when $R(x) > \tau_e$ (`risk_triggered`) or on `Inspect` (`event_triggered`), profiling per-flow latency and `psutil` RSS memory.
   - *Status:* Complete (`18/18` rows); `risk_triggered` cuts SHAP compute by `56.4%` on `E1` and `33.3%` on `E3` while capturing `100%` of `Inspect` alerts.
7. **Gap 7 — Leakage-Free Source-Only Calibration (*Filled for E1/E3*):**
   - *Problem:* Target-domain leakage and duplicate rows inflate IDS results artificially.
   - *Solution:* Enforces 4-way duplicate-grouped source splits, `FrozenPipeline`, `DataSplit` role guards, and automatic `leakage_report` audits.
   - *Status:* Complete; `7/7` leakage audits pass (`0` violations) and `6/6` latest manifests have `34` SHA-256 hashes.
8. **Gap 8 — Semantic Feature Compatibility (*Filled*):**
   - *Problem:* Mixing mismatched units (e.g., microseconds vs. seconds) or unverified columns corrupts cross-dataset training.
   - *Solution:* Enforces `configs/feature_mapping.yaml` unit scaling, excludes `needs_verification` columns per pair, and logs KS/PSI compatibility checks.
   - *Status:* Complete (`feature_compatibility.csv` verified).

### 0.5 Current Project Snapshot (Where We Are Right Now)
- **What is working completely:**
  - All code, leakage guards, streaming ZIP reader, 3-signal risk engine, adversarial attacks, XAI latency profiler, and **151 unit/gate tests** (`pytest -q` passes).
  - **6 out of 8 research gaps** (`Gap 2, 3, 4, 6, 7, 8`) are filled for `E1` and `E3`.
  - **Experiment `E1` (`cic -> unsw`)** is 100% complete across all 3 seeds (`11, 22, 42`).
  - Ready to run in both **local Jupyter** and **Google Colab** (`notebooks/QACS_IDS_Colab_and_Jupyter.ipynb`).
- **What are the only two remaining gaps?**
  1. **Gap 5 (`E3 valid_adversarial`):** A 2-line feature-resolution bug (**B1**) in `scripts/run_gap_evidence.py` left `protocol=null` on `E3`, making `E3` perturbations invalid. Fixing **B1** and re-running `E3` (`--gaps 4 5 6`) completes all `E1/E3` evidence.
  2. **Gap 1 (`E2, E4, E5, E6`):** Blocked only because the ToN-IoT ZIP file on disk is truncated (external data replacement needed later; do not run now).

---

## 1. Research Pipeline Architecture & Phase Relationships

```mermaid
flowchart TD
    P1["Phase 1: Literature & Novelty Framing (docs/novelty_note.md, gap_matrix.csv)"] --> P2["Phase 2: Hypotheses & Baselines (hypotheses.yaml, phase2_baseline_report.md)"]
    P2 --> P3["Phase 3: Streaming Ingestion & Archive Audits (ingestion.py, validation_cli.py)"]
    P3 --> P4["Phase 4: Semantic Feature Mapping & Leakage-Free Splits (feature_mapping.py, preprocessing.py, leakage.py)"]
    P4 --> P5["Phase 5: Core QACS-IDS & Drift Monitor (qacs.py, population_drift.py)"]
    P4 --> P6["Phase 6: Models & Source Calibration (baselines.py, dl_models.py, ensemble.py, calibration.py)"]
    P5 --> P7["Phases 7-9: Three-Signal Risk Engine U+D+V & Selective Gate (uncertainty.py, domain_score.py, constraints.py, risk_fusion.py, selective_gate.py)"]
    P6 --> P7
    P7 --> P10["Phase 10: Query-Limited Black-Box Attacks (query_budget.py, transfer/score/label_attack.py, attack_checkpoint.py)"]
    P7 --> P11["Phase 11: SHAP Reliability & Risk-Triggered XAI (shap_explainer.py, reliability.py, shap_conditions.py, explanation_trigger.py)"]
    P10 --> P11
    P10 --> P12["Phase 12: Statistical Tests, Ablations & Plotting (ablation.py, statistical_tests.py, plotting.py)"]
    P11 --> P12
    P12 --> P13["Phase 13: Paper Outline & Traceability (paper_outline.md, traceability.csv)"]
    P12 --> P14["Phase 14: Final Automated Gate (evidence_validator.py, check_outputs.py, test_final_gate.py)"]
```

### Phase Dependency & Invalidation Matrix

| Phase | Depends On | Consumes | Produces | Invalidated When |
|---|---|---|---|---|
| **P1** | — | Prior literature (`L1`–`L8`) | `novelty_note.md`, `literature_matrix.csv`, `gap_matrix.csv` | Scope/gaps redefined |
| **P2** | P1 | `configs/*.yaml`, `Data_sets/*.zip` | `hypotheses.yaml`, `results/phase2/`, `phase2_*_report.md` | Baseline protocol or sampling seed changes |
| **P3** | P2 | `Data_sets/*.zip`, `dataset_config.yaml` | `archive_integrity.{json,csv}`, `dataset_manifest.json`, `results/phase3/` | Raw archive files change |
| **P4** | P3 | `feature_mapping.yaml`, verified archives | Harmonised DataFrames, `FrozenPipeline`, 4-way splits, `feature_compatibility.csv` | `feature_mapping.yaml` or `max_rows` changes |
| **P5** | P4 | `FrozenPipeline`, `constraints.yaml` | `QACSIDS`, `WindowDriftMonitor` | Feature space or `QACSConfig` schema changes |
| **P6** | P4 | `s_train`, `s_cal`, `s_val` | `rf.joblib`, `calibrator.joblib`, baselines, `StackingEnsemble` | Source split, `model_config.yaml`, or threshold objective changes |
| **P7–9** | P5, P6 | Calibrated $P$, `s_val`, `constraints.yaml` | `domain_ref.joblib`, `risk_config.json`, `ablation_results.csv`, `selective_results.csv` | Model, calibrator, `constraints.yaml`, or `simplex_step` changes |
| **P10** | P7–9 | Frozen `QACSIDS` bundle, `QueryBudget` | `results/checkpoints/`, `attack_results.csv`, `attack_flow_results.csv` | `model_hash`, `feature_mapping_hash`, or `config_hash` changes |
| **P11** | P7–9, P10 | `QACSIDS`, valid adversarial flows from P10 | `shap_reliability.csv`, `shap_pair_manifest.csv`, `xai_latency.csv` | Model, `xai` config, or P10 valid attack flows change |
| **P12** | P7–11 | All `results/tables/*.csv` | `main_summary.csv`, `hypotheses_outcome.csv`, `results/graphs/*.png` | Any upstream table changes |
| **P13** | P1–12 | `docs/*`, `results/tables/`, `results/graphs/` | `paper_outline.md`, `traceability.csv` | Artifact paths or gap statuses change |
| **P14** | P4–12 | All tables, graphs, manifests, audits | `check_outputs.py` pass/fail, `pytest` gate | Any upstream code or evidence change |

---

## 2. Complete Research Phase-by-Phase Documentation (Phases 1–14)

### Phase 1: Literature Review, Gap Identification & Novelty Framing

| Attribute | Details |
|---|---|
| **Objective & Gap Mapping** | Frame research novelty prior to empirical runs across **Gaps 1–8**. |
| **Planned vs. Implemented** | Planned: literature matrix, gap matrix, novelty note, methodological decisions. Implemented: all 4 artifacts exist and are maintained. |
| **Related Files** | [docs/novelty_note.md](file:///d:/final_year_sample/docs/novelty_note.md), [docs/literature_matrix.csv](file:///d:/final_year_sample/docs/literature_matrix.csv), [docs/gap_matrix.csv](file:///d:/final_year_sample/docs/gap_matrix.csv), [docs/DECISIONS.md](file:///d:/final_year_sample/docs/DECISIONS.md) |
| **Inputs → Outputs** | Prior papers `L1`–`L8` (Apruzzese 2021/2022, Sarhan 2022, Geifman 2017, Hendrycks 2017, Slack 2020, Lundberg 2020, Arp 2022) → structured gap/novelty framing separating core contributions (Gaps 1–6) from methodological controls (Gaps 7–8). |
| **Bugs / Fixes / Missing** | None. |
| **Validation & Status** | Verified on disk. **Status: Completed**. |

---

### Phase 2: Pre-Registered Hypotheses, Baseline Reproduction & Error Analysis

| Attribute | Details |
|---|---|
| **Objective & Gap Mapping** | Pre-register hypotheses **H1–H7**; reproduce seed-11 CIC↔UNSW baselines and diagnose transfer errors (**Gap 1, Gap 7**). |
| **Planned vs. Implemented** | Planned: `hypotheses.yaml`, baseline reproduction, post-hoc error/drift analysis. Implemented: all completed for `E1` (CIC→UNSW) and Phase-2 `E2` (repo `E3`, UNSW→CIC). |
| **Related Files** | [docs/hypotheses.yaml](file:///d:/final_year_sample/docs/hypotheses.yaml), [scripts/run_phase2_baselines.py](file:///d:/final_year_sample/scripts/run_phase2_baselines.py), [scripts/run_phase2_error_analysis.py](file:///d:/final_year_sample/scripts/run_phase2_error_analysis.py), [docs/phase2_baseline_report.md](file:///d:/final_year_sample/docs/phase2_baseline_report.md), [docs/phase2_error_analysis.md](file:///d:/final_year_sample/docs/phase2_error_analysis.md), [tests/test_phase2_baselines.py](file:///d:/final_year_sample/tests/test_phase2_baselines.py) |
| **Configuration** | Seed `11`, 6 legacy features, duplicate-grouped 80/20 source split, source-validation Macro-F1 threshold under `5%` FPR cap. |
| **Actual Results** | Corrected `E1` (400-tree RF, thr `0.49`): Acc `50.06%`, Macro-F1 `42.17%`, Attack Recall `11.91%`, FPR `3.19%`. Phase-2 `E2`/`E3` (200-tree RF, thr `0.89`): Acc `66.04%`, Macro-F1 `44.79%`, Attack Recall `10.14%`, FPR `20.24%`. Error analysis revealed class-prevalence shift (`19.70%` vs `55.06%` in E1; `68.09%` vs `19.71%` in E3) and severe feature shift (PSI up to `4.35`, permutation KS `p=0.002`). |
| **Bugs / Naming Drift** | `docs/phase2_baseline_report.md` and `run_phase2_baselines.py` call UNSW→CIC `E2`, whereas `configs/experiment_config.yaml` calls it `E3`. |
| **Missing / Status** | ToN-IoT directions blocked. **Status: Completed (for CIC↔UNSW)**. |

---

### Phase 3: Streaming Data Ingestion, Archive Audits & Tree Stability Studies

| Attribute | Details |
|---|---|
| **Objective & Gap Mapping** | Stream 20+ GB archives without disk extraction, verify integrity, and test RF class weights & tree families (**Gap 1, Gap 7**). |
| **Planned vs. Implemented** | Planned: streaming ZIP/`tar` loader, archive audit CLI, quality checks, initial/stability/tree comparison studies. Implemented: all modules & studies complete. |
| **Related Files** | [src/data/ingestion.py](file:///d:/final_year_sample/src/data/ingestion.py), [src/data/validation.py](file:///d:/final_year_sample/src/data/validation.py), [src/data/validation_cli.py](file:///d:/final_year_sample/src/data/validation_cli.py), [src/data/stratified_sampling.py](file:///d:/final_year_sample/src/data/stratified_sampling.py), [scripts/run_phase3_initial_models.py](file:///d:/final_year_sample/scripts/run_phase3_initial_models.py), [scripts/run_phase3_stability.py](file:///d:/final_year_sample/scripts/run_phase3_stability.py), [scripts/run_phase3_tree_comparison.py](file:///d:/final_year_sample/scripts/run_phase3_tree_comparison.py), [docs/project_audit.md](file:///d:/final_year_sample/docs/project_audit.md), [tests/test_ingestion.py](file:///d:/final_year_sample/tests/test_ingestion.py), `tests/test_phase3_*.py` |
| **Archive Audit Results** | From [archive_integrity.json](file:///d:/final_year_sample/results/dataset_audit/archive_integrity.json): CIC (`235,102,953` B, `crc_passed`, 8 CSVs), UNSW (`20,615,186,474` B, `stream_listing_passed`, 739 entries via `bsdtar`/`tar`), ToN-IoT (`21,456,651,324` B, **FAILED** truncated after 1,127 entries). |
| **Model Stability Results** | From [phase3_stability_report.md](file:///d:/final_year_sample/docs/phase3_stability_report.md) & [phase3_tree_comparison_20261126T095029647561Z.md](file:///d:/final_year_sample/docs/phase3_tree_comparison_20261126T095029647561Z.md): On E1 source validation, `HistGradientBoosting_unweighted` (`0.8549 ± 0.0244`) marginally led `RandomForest_balanced` (`0.8545 ± 0.0199`). On E2/UNSW→CIC, no tree family met the 5% FPR cap across all 3 seeds. |
| **Bugs Found & Fixed** | 1) `validation.py` `duplicate_rows` included `__source_row_number` → **Fixed** to drop `__source_file`, `__source_member`, `__source_row_number`. 2) `stratified_sampling.py` Phase 2 didn't backfill from `remaining_attack` when `benign_df` was small → **Fixed**. 3) Unresolved: `audit_archive` returns `"missing"` for directory paths (`ingestion.py`). |
| **Missing / Status** | ToN-IoT archive replacement blocked. **Status: Partially Completed (CIC & UNSW Verified; ToN-IoT Blocked)**. |

---

### Phase 4: Semantic Feature Mapping & Leakage-Free Calibration Controls

| Attribute | Details |
|---|---|
| **Objective & Gap Mapping** | Enforce semantic feature compatibility (**Gap 8**) and programmatic source-only calibration/splitting (**Gap 7**). |
| **Related Files** | [configs/feature_mapping.yaml](file:///d:/final_year_sample/configs/feature_mapping.yaml), [src/data/feature_mapping.py](file:///d:/final_year_sample/src/data/feature_mapping.py), [src/data/feature_mapping_cli.py](file:///d:/final_year_sample/src/data/feature_mapping_cli.py), [src/data/preprocessing.py](file:///d:/final_year_sample/src/data/preprocessing.py), [src/data/alignment.py](file:///d:/final_year_sample/src/data/alignment.py), [src/utils/leakage.py](file:///d:/final_year_sample/src/utils/leakage.py), [tests/test_leakage_and_mapping.py](file:///d:/final_year_sample/tests/test_leakage_and_mapping.py) |
| **Internal Workflow** | `resolve_common_features` filters to `USABLE = {"equivalent", "transformable"}`. `harmonise()` applies unit scales (`1e-6` for CIC `Flow Duration`) and computes `legacy` (6 numeric features) or `extended` (11 features). `build_source_four_way` creates disjoint duplicate-grouped splits (`60%` `source_train`, `10%` `source_calibration`, `10%` `source_val`, `20%` `source_final_validation`). `FrozenPipeline` locks `SimpleImputer` + `RobustScaler` / `OrdinalEncoder` on `source_train`. |
| **Actual Results** | `results/tables/leakage_audit_summary.csv`: all 7 audit JSONs (`E1-FE2_s11`, `E1_s{11,22,42}`, `E3_s{11,22,42}`) report `passed=True, n_violations=0`. `E1` mean PSI = `1.91–2.07`, mean KS = `0.375–0.394`. |
| **Bugs Found & Fixed** | 1) `feature_mapping_cli.py` `--check` flag was unused → **Fixed**. 2) `run_gap_evidence.py` loaded `[src]` alone instead of `[src, tgt]`, pulling `protocol` into `E3` (**Unresolved in `run_gap_evidence.py`**). |
| **Status** | **Completed (Gaps 7 & 8 for E1/E3; ToN-IoT mappings unverified)**. |

---

### Phase 5: Core QACS-IDS Architecture & Population Drift Monitoring

| Attribute | Details |
|---|---|
| **Objective & Gap Mapping** | Assemble the end-to-end `QACSIDS` decision engine and window-level PSI/KS drift monitor (**Gaps 1–3**). |
| **Related Files** | [src/qacs.py](file:///d:/final_year_sample/src/qacs.py), [src/monitoring/population_drift.py](file:///d:/final_year_sample/src/monitoring/population_drift.py), [src/utils/experiment_manifest.py](file:///d:/final_year_sample/src/utils/experiment_manifest.py), [src/utils/io.py](file:///d:/final_year_sample/src/utils/io.py), [src/utils/seed.py](file:///d:/final_year_sample/src/utils/seed.py), [tests/test_qacs_and_defense.py](file:///d:/final_year_sample/tests/test_qacs_and_defense.py) |
| **Internal Workflow** | `QACSIDS.signals(raw_df)` transforms `raw_df` → `p_raw` → `calibrator.predict(p_raw)` → $U(x), D(x), (V(x), \text{hard})$. `decide()` outputs `accept = (R <= tau) & (~hard)`, `label = (p >= threshold).astype(int)`, `explain = (R > tau_e) | (~accept)`. `save_bundle()` persists joblib/json artifacts. |
| **Bugs Found & Fixed** | `experiment_manifest.py:validate_manifest` used `not manifest.get(key)`, falsely rejecting `seed=0` → **Fixed**. |
| **Status** | **Completed**. |

---

### Phase 6: Baseline ML/DL Models & Probability Calibration

| Attribute | Details |
|---|---|
| **Objective & Gap Mapping** | Train classical baselines, PyTorch MLP, StackingEnsemble, and source-only isotonic/Platt calibrators (**Gap 1, Gap 7**). |
| **Related Files** | [src/models/baselines.py](file:///d:/final_year_sample/src/models/baselines.py), [src/models/calibration.py](file:///d:/final_year_sample/src/models/calibration.py), [src/models/dl_models.py](file:///d:/final_year_sample/src/models/dl_models.py), [src/models/ensemble.py](file:///d:/final_year_sample/src/models/ensemble.py), [src/models/random_forest.py](file:///d:/final_year_sample/src/models/random_forest.py), [configs/model_config.yaml](file:///d:/final_year_sample/configs/model_config.yaml), [scripts/freeze_e1_baseline.py](file:///d:/final_year_sample/scripts/freeze_e1_baseline.py), [scripts/run_e1_class_weight_ablation.py](file:///d:/final_year_sample/scripts/run_e1_class_weight_ablation.py) |
| **Configuration** | RF: `n_estimators=200, max_depth=20, min_samples_leaf=2, class_weight=balanced, n_jobs=1`; Calibration: `isotonic`; Threshold cap: `source_fpr_cap=0.05`. |
| **Bugs Found & Fixed** | 1) `ensemble.py:predict()` returned `bool` instead of `int` → **Fixed**. 2) `random_forest.py:tune_rf` lacked `n_iter <= 0` guard → **Fixed**. 3) `run_pair.py` hardcoded `"shift_validation_applied": False` → **Fixed**. 4) Unresolved: `tune_ensemble` evaluates `s_val` after fitting meta-learner on `s_val`. |
| **Status** | **Completed**. |

---

### Phases 7–9: Three-Signal Risk Engine ($U, D, V$) & Selective Prediction Gate

| Attribute | Details |
|---|---|
| **Objective & Gap Mapping** | Implement and calibrate uncertainty $U(x)$, domain unfamiliarity $D(x)$, constraint validity $V(x)$, and selective abstention (**Gaps 2 & 3**). |
| **Related Files** | [src/defense/uncertainty.py](file:///d:/final_year_sample/src/defense/uncertainty.py), [src/defense/domain_score.py](file:///d:/final_year_sample/src/defense/domain_score.py), [src/defense/constraints.py](file:///d:/final_year_sample/src/defense/constraints.py), [src/defense/risk_fusion.py](file:///d:/final_year_sample/src/defense/risk_fusion.py), [src/defense/selective_gate.py](file:///d:/final_year_sample/src/defense/selective_gate.py), [configs/constraints.yaml](file:///d:/final_year_sample/configs/constraints.yaml) |
| **Algorithms** | $U(x)$: binary Shannon entropy $/ \ln 2$. $D(x)$: 5-NN KD-tree distance (or AE MSE) divided by `source_val` 99th percentile. $V(x)$: AST-parsed YAML rule violation fraction + `hard_invalid`. `calibrate_weights_and_tau` grid-searches simplex weights (`step=0.1`, `target_coverage=0.8`) on `source_val`. |
| **Actual Results** | At `target_coverage=0.8`: `E1` `A7_U_D_V` selective risk = `0.3384` (vs `A1_U_only` `0.3618`, `A2_D_only` `0.4233`, `A3_V_only` `0.4821`; accepted FPR `0.0091`). `E3` `A7_U_D_V` selective risk = `0.3295` at `0.2994` coverage (degraded by `protocol: null` bug). |
| **Bugs Found & Fixed** | 1) `risk_fusion.py` lacked `any(active)` guard → **Fixed**. 2) `constraints.py` copied entire DataFrame on every `.score()` call → **Optimized** to copy/cast only referenced columns. |
| **Status** | **Completed (Gaps 2 & 3 Evidence Verified for E1 & E3)**. |

---

### Phase 10: Query-Limited Black-Box Adversarial Evaluation

| Attribute | Details |
|---|---|
| **Objective & Gap Mapping** | Evaluate `transfer`, `score`, and `label` attacks at budgets `25, 50, 100, 250` on `200` target attack flows with perturbation validity auditing (**Gap 4**). |
| **Related Files** | [src/attacks/query_budget.py](file:///d:/final_year_sample/src/attacks/query_budget.py), [src/attacks/attack_evaluation.py](file:///d:/final_year_sample/src/attacks/attack_evaluation.py), [src/attacks/score_attack.py](file:///d:/final_year_sample/src/attacks/score_attack.py), [src/attacks/label_attack.py](file:///d:/final_year_sample/src/attacks/label_attack.py), [src/attacks/transfer_attack.py](file:///d:/final_year_sample/src/attacks/transfer_attack.py), [src/attacks/attack_checkpoint.py](file:///d:/final_year_sample/src/attacks/attack_checkpoint.py), [tests/test_query_budget.py](file:///d:/final_year_sample/tests/test_query_budget.py), [tests/test_attack_accounting.py](file:///d:/final_year_sample/tests/test_attack_accounting.py) |
| **Actual Results** | All **72/72** rows in `attack_results.csv` & `attack_validity.csv`: `E1` valid perturbation rate = `1.0000`, mean valid evasion = `0.3479` (s11), `0.3812` (s22), `0.4913` (s42). `E3` valid perturbation rate = `0.0000` across all 36 rows (`invalid_count = 200` to `50,000`) due to `protocol: null`. |
| **Bugs Found & Fixed** | `query_budget.py:validate()` used `assert` (disabled under `python -O`) → **Fixed** to raise `RuntimeError`, and updated `test_query_budget.py`. |
| **Status** | **Completed (72/72 E1/E3 Configs Executed & Validated; E3 Re-run Needed After Feature Fix)**. |

---

### Phase 11: SHAP Reliability & Risk-Triggered XAI

| Attribute | Details |
|---|---|
| **Objective & Gap Mapping** | Measure 4D SHAP reliability across 4 conditions (`MIN_PAIRS=100`) and benchmark `always_on` vs `risk_triggered` vs `event_triggered` XAI latency (**Gaps 5 & 6**). |
| **Related Files** | [src/explainability/shap_explainer.py](file:///d:/final_year_sample/src/explainability/shap_explainer.py), [src/explainability/reliability.py](file:///d:/final_year_sample/src/explainability/reliability.py), [src/explainability/shap_conditions.py](file:///d:/final_year_sample/src/explainability/shap_conditions.py), [src/explainability/shap_pairing.py](file:///d:/final_year_sample/src/explainability/shap_pairing.py), [src/explainability/explanation_trigger.py](file:///d:/final_year_sample/src/explainability/explanation_trigger.py), [src/evaluation/latency_profiler.py](file:///d:/final_year_sample/src/evaluation/latency_profiler.py), [tests/test_shap_conditions.py](file:///d:/final_year_sample/tests/test_shap_conditions.py), [tests/test_latency_percentiles.py](file:///d:/final_year_sample/tests/test_latency_percentiles.py) |
| **Actual Results** | **Gap 6 (18/18 rows complete):** `risk_triggered` cuts SHAP time from `179.90s` → `78.52s` on E1 (`43.8%` explained) and `160.92s` → `107.36s` on E3 (`69.7%` explained). **Gap 5 (21/24 rows complete):** `E1` has `1799–2000` pairs across all 4 conditions; `E3` has `2000` pairs for 3 conditions and `0` (`NaN`) for `valid_adversarial` across seeds `11, 22, 42`. |
| **Status** | **Partially Completed (Gap 6 Complete; Gap 5 Blocked on E3 `valid_adversarial`)**. |

---

### Phase 12: Statistical Tests, Ablations & Plotting

| Attribute | Details |
|---|---|
| **Objective & Gap Mapping** | Run A1–A7 ablations, bootstrap CIs, paired Wilcoxon tests with Holm correction, hypothesis outcomes (`H1`–`H7`), and generate all PNG figures (**Gaps 1–8**). |
| **Related Files** | [src/evaluation/ablation.py](file:///d:/final_year_sample/src/evaluation/ablation.py), [src/evaluation/metrics.py](file:///d:/final_year_sample/src/evaluation/metrics.py), [src/evaluation/statistical_tests.py](file:///d:/final_year_sample/src/evaluation/statistical_tests.py), [src/evaluation/plotting.py](file:///d:/final_year_sample/src/evaluation/plotting.py), [scripts/make_tables.py](file:///d:/final_year_sample/scripts/make_tables.py) |
| **Actual Results** | `hypotheses_outcome.csv`: `H4, H5, H6, H7` = `supported`; `H1, H2` = `inconclusive (insufficient pairs)`; `H3` = `not supported / inconclusive` (`p_adj_holm=0.6875`). All 22+ PNGs generated in `results/graphs/`. |
| **Bugs Found & Fixed** | `make_tables.py` left audit JSON handles unclosed → **Fixed** with `with open(...)`. |
| **Status** | **Completed (Will Refresh Automatically After E3 Re-run)**. |

---

### Phase 13: Paper Outline & Traceability

| Attribute | Details |
|---|---|
| **Objective & Gap Mapping** | Map 15 paper sections and Hypotheses `H1`–`H7` to exact codebase/table/figure artifacts. |
| **Related Files** | [docs/paper_outline.md](file:///d:/final_year_sample/docs/paper_outline.md), [docs/traceability.csv](file:///d:/final_year_sample/docs/traceability.csv) |
| **Remaining Update** | Update status strings in `docs/gap_matrix.csv` and `docs/traceability.csv` (which still state Gap 4 & Gap 6 evidence is missing) once `check_outputs.py` passes. |
| **Status** | **Completed (Docs Refresh Needed After Phase 14 Gate Passes)**. |

---

### Phase 14: Final Automated Gate & Reproducibility Verification

| Attribute | Details |
|---|---|
| **Objective & Gap Mapping** | Enforce strict completeness, numerical agreement, manifest SHA-256 hashes, and unit/gate tests (**All Gaps**). |
| **Related Files** | [src/evaluation/evidence_validator.py](file:///d:/final_year_sample/src/evaluation/evidence_validator.py), [scripts/check_outputs.py](file:///d:/final_year_sample/scripts/check_outputs.py), [tests/test_final_gate.py](file:///d:/final_year_sample/tests/test_final_gate.py), [tests/test_gap_evidence.py](file:///d:/final_year_sample/tests/test_gap_evidence.py), [tests/test_evidence_validator.py](file:///d:/final_year_sample/tests/test_evidence_validator.py), [tests/test_audit_fixes.py](file:///d:/final_year_sample/tests/test_audit_fixes.py) |
| **Actual Test Results** | `pytest -q`: **151 passed, 1 skipped, 3 warnings** (28.53s). `python scripts/check_outputs.py`: **exited 1** with 12 Gap 5 errors (all for `E3/seed={11,22,42}/valid_adversarial`); Gap 4, Gap 6, Gap 7, and all `E1` checks passed. |
| **Bugs Found & Fixed** | `check_outputs.py` unused `_read()` removed; `test_gap_evidence.py` plot glob aligned with `risk_coverage_{exp}_s*.png`. |
| **Status** | **Partially Completed (`pytest` Passes; `check_outputs.py` Blocked on E3 Gap 5)**. |

---

## 3. Detailed Bug & Root-Cause Register

| ID | Phase | Location | Root Cause (Confirmed vs. Unresolved) | Impact / Invalidated Outputs | Fix Applied or Required |
|---|---|---|---|---|---|
| **B1** | P4 / P10 / P11 | [scripts/run_gap_evidence.py](file:///d:/final_year_sample/scripts/run_gap_evidence.py#L245-L256) | **Confirmed:** Calls `load_harmonised_data([src], ...)` instead of resolving common features for `[src, tgt]`. Includes `protocol` in `E3` (`unsw->cic`), which is `null` on CIC, causing `ConstraintValidator`'s `known_protocol` rule to return `V=0.25`. | Invalidates `E3` valid perturbation rate (`0.0`), collapses `E3` selective coverage (`29.94%`), and leaves `E3 valid_adversarial` with `0` SHAP pairs (`check_outputs.py` fails). | **Required:** Resolve `pair_features = resolve_common_features(mapping, [src, tgt], allow_unverified=synthetic)` and pass `features_by_dataset`; re-run `E3` (`--gaps 4 5 6`). |
| **B2** | P3 | `Data_sets/OneDrive_2026-11-21 (1).zip` | **Confirmed:** Archive is truncated on disk after 1,127 internal entries. | Blocks `E2, E4, E5, E6` (Gap 1). | **External:** User must replace archive (do not run E2/E4/E5/E6 now). |
| **B3** | P10 | [src/attacks/query_budget.py](file:///d:/final_year_sample/src/attacks/query_budget.py#L67-L81) | **Confirmed:** `validate()` used `assert`, stripped by `python -O`. | Budget mismatch checks bypassed in `-O` mode. | **Fixed:** Raises `RuntimeError`; verified with `python -O -m pytest` (24 passed). |
| **B4** | P5 | [src/utils/experiment_manifest.py](file:///d:/final_year_sample/src/utils/experiment_manifest.py#L149-L152) | **Confirmed:** `not manifest.get(key)` failed when `seed == 0`. | False missing-field failure for `seed=0`. | **Fixed:** Explicit `None`/`""`/`{}` check; verified in `test_audit_fixes.py`. |
| **B5** | P3 | [src/data/validation.py](file:///d:/final_year_sample/src/data/validation.py#L79-L84) | **Confirmed:** `duplicate_rows` dropped `__source_file` but kept `__source_row_number`. | Masked true duplicate count when `include_source_row=True`. | **Fixed:** Drops `__source_file`, `__source_member`, `__source_row_number`. |
| **B6** | P6 | [src/models/ensemble.py](file:///d:/final_year_sample/src/models/ensemble.py#L109-L110) | **Confirmed:** `predict()` returned `bool`; `tune_ensemble` evaluates `s_val` after fitting meta-learner on `s_val`. | Type mismatch (`bool` vs `int`) and optimistic meta-learner tuning. | **Fixed** `predict()` `.astype(int)`. Tuning split separation **Unresolved**. |
| **B7** | P6 / P7 | [src/models/random_forest.py](file:///d:/final_year_sample/src/models/random_forest.py#L19-L20), [src/defense/risk_fusion.py](file:///d:/final_year_sample/src/defense/risk_fusion.py#L51-L52) | **Confirmed:** `n_iter=0` or `active=(0,0,0)` left `best=None` → `TypeError`. | Crash on degenerate inputs. | **Fixed:** Explicit `ValueError` guards; verified in `test_audit_fixes.py`. |
| **B8** | P6 | [scripts/run_pair.py](file:///d:/final_year_sample/scripts/run_pair.py#L585-L588) | **Confirmed:** Hardcoded `"shift_validation_applied": False`. | Inaccurate bundle metadata. | **Fixed:** Computed dynamically. |
| **B9** | P3 | [src/data/stratified_sampling.py](file:///d:/final_year_sample/src/data/stratified_sampling.py#L90-L96) | **Confirmed:** No backfill from `remaining_attack` when `benign_df` is small. | Returned fewer than `max_rows`. | **Fixed:** Added backfill; verified in `test_audit_fixes.py`. |
| **B10** | P1 / Env | [requirements.txt](file:///d:/final_year_sample/requirements.txt#L8) | **Confirmed:** `psutil>=5.9.0>=1.3.0` malformed specifier. | `pip install -r requirements.txt` failure. | **Fixed:** `psutil>=5.9.0`. |
| **B11** | P3 | [src/data/ingestion.py](file:///d:/final_year_sample/src/data/ingestion.py) | **Confirmed:** `audit_archive` returns `"missing"` for raw directories. | Blocks directory-based datasets in `validation_cli`. | **Unresolved** (low priority; archives are ZIPs). |

---

## 4. Detailed Research Gap Status (Gaps 1–8)

- **Gap 1 (Cross-Benchmark Generalisation — H1):** **Partial (2/6 directions).** `E1` (`Macro-F1=0.4488 ± 0.0464`) and `E3` (`0.4480 ± 0.0071`) show severe drop vs within-dataset (`0.9951`, `0.9946`). `E2, E4, E5, E6` blocked by truncated ToN-IoT archive (**do not run now**). `H1` is `inconclusive (n=4)`.
- **Gap 2 (Three-Signal Risk Engine $U, D, V$ — H2):** **Filled (E1 & E3, seeds `11, 22, 42`).** 210 rows in `ablation_results.csv`. On `E1` at `0.8` coverage, `A7_U_D_V` (`0.3384`) beats all single signals (`U: 0.3618`, `D: 0.4233`, `V: 0.4821`). `H2` is `inconclusive (insufficient pairs)` due to blocked ToN-IoT.
- **Gap 3 (Selective Prediction — H3):** **Filled (E1 & E3, seeds `11, 22, 42`).** 54 rows in `selective_results.csv`. `E1` accepted FPR drops to `0.0091` at `0.5526` coverage. `H3` is `not supported / inconclusive` (`p_adj_holm=0.6875`).
- **Gap 4 (Query-Limited Black-Box Robustness — H4):** **Filled (72/72 E1/E3 configs).** `H4` is `supported` (valid evasion by budget: `{25: 0.194, 50: 0.203, 100: 0.203, 250: 0.214}`). `E3` valid rate is `0.0` due to **B1** (`protocol: null`).
- **Gap 5 (SHAP Reliability Monitoring — H5):** **Partial (21/24 rows).** `H5` is `supported` on available rows (`E1` `valid_adversarial` cosine `0.8806`, overlap@5 `0.9031`), but `E3` `valid_adversarial` (seeds `11, 22, 42`) has `0` pairs due to **B1**.
- **Gap 6 (Risk-Triggered XAI Latency — H6):** **Filled (18/18 rows).** `H6` is `supported`: `risk_triggered` reduces SHAP compute from `179.90s` → `78.52s` on `E1` and `160.92s` → `107.36s` on `E3`, capturing `100%` of `Inspect` events.
- **Gap 7 (Leakage-Free Calibration — H7):** **Filled (E1 & E3).** All 7 audit files pass (`passed=True, n_violations=0`) and all 6 latest `results/manifests/*.json` have `status="completed"` with `34` SHA-256 hashes.
- **Gap 8 (Semantic Feature Compatibility — H7):** **Filled.** Pairwise common features verified for CIC↔UNSW; ToN-IoT/byte features properly gated as `needs_verification`.

---

## 5. Implementation Roadmap Status (Phases 1–8)

| Roadmap Phase | Objective | Status | Completed | Remaining / Blocker |
|---|---|---|---|---|
| **R1** | Critical bugs & integrity fixes | **Completed** | `requirements.txt`, `QueryBudget`, `validate_manifest`, `validation.py`, `ensemble.py`, `tune_rf`, `risk_fusion.py`, `run_pair.py` | None |
| **R2** | Structure & code cleanup | **Completed** | Removed unused `_read()`, wired `--check`, updated `.gitignore`, added `notebooks/` for Colab/Jupyter | Optional: separate `scripts/core/` vs `scripts/studies/` |
| **R3** | Reporting & plot alignment | **Completed** | Fixed `make_tables.py` file handles & `test_gap_evidence.py` plot glob | None |
| **R4** | Missing evidence & data blockers | **Partial** | `E1` & `E3` Gaps 4 & 6 generated (`run_gap_evidence.py`) | Fix **B1** in `run_gap_evidence.py` & re-run `E3`; ToN-IoT archive blocked |
| **R5** | Path centralization & sampling | **Partial** | Fixed `stratified_sampling.py` backfill | Central `src/utils/paths.py` & directory `audit_archive` |
| **R6** | End-to-end integration | **Partial** | `pytest -q` passes (`151 passed, 1 skipped`); `make_tables.py` passes | `check_outputs.py` awaits `E3` Gap 5 fix |
| **R7** | Performance optimization | **Partial** | `ConstraintValidator.score()` column-subset optimization | `load_dataset` concat, `compare_strategies`, `train_mlp` DataLoader |
| **R8** | Final testing & validation | **Completed (Code)** | Added `test_audit_fixes.py` (8 tests); verified `-O` mode | Refresh `docs/gap_matrix.csv` & `traceability.csv` after **B1** fix |

---

## 6. Experiment Completion & Metrics Matrix (`E1`–`E6`, `E1-FE2`, `E1-CW`, `WITHIN_E1`, `WITHIN_E3`)

Extracted directly from [results/tables/main_results.csv](file:///d:/final_year_sample/results/tables/main_results.csv) and [README.md](file:///d:/final_year_sample/README.md):

| Exp | Source $\to$ Target | Seed | Source Rows | Target Rows | Features | Accuracy | Precision | Macro-F1 | Attack Recall | FPR | ROC-AUC | PR-AUC | Selective Risk | Coverage | Accepted FPR | Threshold | Mean PSI / KS | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **E1** | `cic -> unsw` | 11 | 200,000 | 82,332 | 6 | `55.06%` | `86.63%` | `50.24%` | `21.74%` | `4.11%` | `73.72%` | `74.36%` | `0.3263` | `55.47%` | `1.46%` | `0.42` | `2.066 / 0.394` | **Complete** |
| **E1** | `cic -> unsw` | 22 | 200,000 | 82,332 | 6 | `50.16%` | `83.19%` | `42.21%` | `11.87%` | `2.94%` | `71.60%` | `73.07%` | `0.3463` | `54.47%` | `0.64%` | `0.44` | `1.929 / 0.375` | **Complete** |
| **E1** | `cic -> unsw` | 42 | 200,000 | 82,332 | 6 | `50.15%` | `83.14%` | `42.20%` | `11.87%` | `2.95%` | `72.21%` | `73.40%` | `0.3425` | `55.83%` | `0.63%` | `0.55` | `1.913 / 0.385` | **Complete** |
| **E1-FE2** | `cic -> unsw` (extended) | 11 | 200,000 | 82,332 | 11 | `53.30%` | — | `47.96%` | `19.33%` | `5.09%` | — | — | — | — | — | — | — | **Complete** |
| **E1-CW** | `cic -> unsw` (`balanced_subsample`) | 11 | 200,000 | 82,332 | 11 | `53.28%` | — | `47.93%` | `19.29%` | `5.08%` | — | — | — | — | — | — | — | **Complete** |
| **E2** | `cic -> ton` | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | **BLOCKED** (ToN-IoT truncated) |
| **E3** | `unsw -> cic` | 11 | 175,341 | 200,000 | 7* | `80.07%` | `0.00%` | `44.47%` | `0.00%` | `0.27%` | `43.34%` | `16.95%` | `0.3945` | `4.06%` | `8.09%` | `0.95` | `1.579 / 0.482` | **Partial** (Gap 5 `valid_adversarial` = 0) |
| **E3** | `unsw -> cic` | 22 | 175,341 | 200,000 | 7* | `79.57%` | `0.21%` | `44.32%` | `0.01%` | `0.90%` | `39.73%` | `16.42%` | `0.1480` | `43.26%` | `1.92%` | `0.91` | `1.555 / 0.477` | **Partial** (Gap 5 `valid_adversarial` = 0) |
| **E3** | `unsw -> cic` | 42 | 175,341 | 200,000 | 7* | `67.63%` | `12.02%` | `45.61%` | `10.16%` | `18.26%` | `40.17%` | `16.47%` | `0.4460` | `42.50%` | `40.50%` | `0.78` | `1.433 / 0.476` | **Partial** (Gap 5 `valid_adversarial` = 0) |
| **E4** | `unsw -> ton` | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | **BLOCKED** (ToN-IoT truncated) |
| **E5** | `ton -> cic` | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | **BLOCKED** (ToN-IoT truncated) |
| **E6** | `ton -> unsw` | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | **BLOCKED** (ToN-IoT truncated) |
| **WITHIN_E1** | `cic -> cic` | 11 | — | — | 6 | `99.50%` | `99.02%` | `99.34%` | `99.02%` | `0.34%` | `99.50%` | `99.26%` | `0.0030` | `82.50%` | `0.00%` | — | — | **Complete** |
| **WITHIN_E1** | `cic -> cic` | 22 | — | — | 6 | `99.75%` | `100.00%` | `99.67%` | `99.03%` | `0.00%` | `100.00%` | `99.99%` | `0.0000` | `99.50%` | `0.00%` | — | — | **Complete** |
| **WITHIN_E3** | `unsw -> unsw` | 11 | — | — | 7* | `99.00%` | `98.61%` | `98.91%` | `98.61%` | `0.78%` | `99.98%` | `99.96%` | `0.0100` | `100.00%` | `0.78%` | — | — | **Complete** |
| **WITHIN_E3** | `unsw -> unsw` | 22 | — | — | 7* | `100.00%` | `100.00%` | `100.00%` | `100.00%` | `0.00%` | `100.00%` | `100.00%` | `0.0000` | `100.00%` | `0.00%` | — | — | **Complete** |

*\*Note: `E3` (`run_gap_evidence.py`) used 7 features (`flow_duration_s`, `fwd_packets`, `bwd_packets`, `protocol`, `total_packets`, `packet_rate`, `fwd_bwd_pkt_ratio`) because `protocol` was resolved from UNSW alone (**B1**); `E1` used the 6 common features without `protocol`.*

---

### 6.1 `E1` Data (`cic -> unsw` | CIC-IDS2017 $\to$ UNSW-NB15)

| Aspect | Verified Value / Output | Source / Explanation |
|---|---|---|
| **Direction & Archive** | Source: `CIC-IDS2017` (`MachineLearningCSV.zip`, `crc_passed`, 200,000 sampled rows) $\to$ Target: `UNSW-NB15` (`OneDrive_2026-11-21.zip`, `UNSW_NB15_testing-set.csv`, 82,332 rows) | Both archives verified; UNSW official testing CSV used strictly as target (`target_test`). |
| **Feature Set (6)** | `flow_duration_s`, `fwd_packets`, `bwd_packets`, `total_packets`, `packet_rate`, `fwd_bwd_pkt_ratio` | `Protocol` absent from CIC zip; byte features excluded as `needs_verification`. |
| **Gap 1 (Classification)** | **Seed 11:** Acc `55.06%`, Macro-F1 `50.24%`, Recall `21.74%`, FPR `4.11%`, AUC `73.72%`<br>**Seed 22:** Acc `50.16%`, Macro-F1 `42.21%`, Recall `11.87%`, FPR `2.94%`, AUC `71.60%`<br>**Seed 42:** Acc `50.15%`, Macro-F1 `42.20%`, Recall `11.87%`, FPR `2.95%`, AUC `72.21%` | **Mean Macro-F1:** `0.4488 ± 0.0464` (vs within-dataset CIC `0.9951`). |
| **Gap 2 (Ablations @0.8)** | `A7_U_D_V` (`0.3384`) < `A4_U_D` (`0.3604`) < `A1_U_only` (`0.3618`) = `A5_U_V` (`0.3618`) < `A2_D_only` (`0.4233`) < `A6_D_V` (`0.4448`) < `A3_V_only` (`0.4821`) | Full 3-signal fusion (`A7`) achieves the lowest selective risk. |
| **Gap 3 (Selective @0.8)** | `qacs_three_signal`: Risk `0.3384`, Coverage `55.26%`, Accepted FPR `0.91%`<br>`uncertainty_only`: Risk `0.3618`, Coverage `60.55%`, Accepted FPR `0.88%` | Abstention cuts accepted FPR from `2.94%–4.11%` down to `0.63%–1.46%`. |
| **Gap 4 (Attacks, 36 rows)** | Valid Perturbation Rate: **`100%`** (`1.0000`) across all 3 seeds & 4 budgets.<br>Mean Valid Evasion: `0.3479` (s11), `0.3812` (s22), `0.4913` (s42). Max mean queries: `134.8` | Budget accounting (`25, 50, 100, 250`) and `ConstraintValidator` passed on all 36 configs. |
| **Gap 5 (SHAP, 12 rows)** | `clean_source` (`2000` pairs, cosine `1.000`), `small_noise` (`2000`, `0.9378`), `cross_benchmark` (`2000`, `0.7741`), `valid_adversarial` (`1799.7`, `0.8806`) | Complete across all 3 seeds (`>=100` matched pairs in every condition). |
| **Gap 6 (XAI Latency)** | `always_on`: `179.90s` (`100%` explained, `648.4 MB` RSS)<br>`risk_triggered`: `78.52s` (`43.8%` explained, `100%` Inspect capture, `~2.3x` faster SHAP) | Cuts SHAP compute by **56.4%** while explaining 100% of Inspect events. |
| **Gap 7 & 8 (Audits/Shift)** | Leakage audits: `3/3` PASS (`0` violations). Mean PSI `1.913–2.066`, Mean KS `0.375–0.394` | Manifests (`E1_s11_6e01cbad`, `E1_s22_cb7ece74`, `E1_s42_19bc02ee`) `completed` (`34` hashes). |
| **Why This Output Came** | Source CIC (`19.70%` attacks) vs Target UNSW (`55.06%` attacks) has a **+35.36 pp prior shift** and **PSI up to 4.35** (`flow_duration_s`, `bwd_packets`). Source-only thresholds (`0.42–0.55`) stay conservative (`FPR <= 4.11%`), causing low recall (`11.9%–21.7%`) on UNSW Exploits/Worms/Reconnaissance. | Verified in `docs/phase2_error_analysis.md` & `results/reports/results_driven_model_improvement.md`. |
| **What Next (Fill / Improve / Retrain)** | 1. **Gaps 2–8:** Already **100% filled** for `E1`.<br>2. **Accuracy Improvement:** (a) Test `stratified_attack_sample` on CIC (`src/data/stratified_sampling.py`); (b) Verify byte-count semantics (`fwd_bytes`, `bwd_bytes`) in `feature_mapping.yaml` to unlock 5 more features; (c) Compare `HistGradientBoosting` / `ExtraTrees` vs RF under 5% source FPR cap; (d) Test `SourceQuantileAligner` (`src/data/alignment.py`) or unsupervised target-feature adaptation in a separately named experiment. | Follow `README.md` "Next Accuracy-Improvement Steps" without tuning on UNSW test labels. |

---

### 6.2 `E1-FE2` & `E1-CW` Data (Controlled `E1` Ablation Variants, Seed 11)

| Variant | Purpose | Features / Config | Target UNSW Metrics (82,332 rows) | Why This Output Came & What Next |
|---|---|---|---|---|
| **`E1-FE2`** | Test derived packet asymmetry, ratios & log features | 11 features (`extended`), frozen RF hyperparameters | Acc `53.30%`, Macro-F1 `47.96%`, Attack Recall `19.33%`, FPR `5.09%` (vs frozen E1 baseline `53.27% / 47.93% / 19.29%`) | **Why:** Derived algebraic transforms of the same 3 primitives (`dur, spkts, dpkts`) cannot overcome cross-domain distribution shift.<br>**Next:** Do not retain extra derived features alone; add verified new raw measurements (`bytes`) or domain alignment. |
| **`E1-CW`** | Compare `balanced` vs `balanced_subsample` on CIC val | 11 features (`extended`), `balanced_subsample` selected on CIC val | Acc `53.28%`, Macro-F1 `47.93%`, Attack Recall `19.29%`, FPR `5.08%` | **Why:** CIC-val gain (`87.43%` vs `86.88%`) did not transfer to UNSW.<br>**Next:** Complete; keep `balanced` RF baseline. |

---

### 6.3 `E2` Data (`cic -> ton` | CIC-IDS2017 $\to$ ToN-IoT)

| Aspect | Status / Details |
|---|---|
| **Direction & Archives** | Source: `CIC-IDS2017` (`MachineLearningCSV.zip`, `valid`) $\to$ Target: `ToN-IoT` (`Data_sets/OneDrive_2026-11-21 (1).zip`, **BLOCKED**) |
| **All Gap Outputs (1–8)** | **Not Executed / Missing** across Gaps 1–8 (`E2` is explicitly excluded in `configs/experiment_config.yaml` and `scripts/check_outputs.py`). |
| **Why This Output Came** | `OneDrive_2026-11-21 (1).zip` fails streaming archive listing as **truncated** after 1,127 internal entries. Additionally, `fwd_packets` and `bwd_packets` for ToN-IoT are marked `needs_verification` in `configs/feature_mapping.yaml`. |
| **What Next (Fill / Retrain / Improve)** | *(Do NOT run now per current priority.)* When ready: (1) Replace `Data_sets/OneDrive_2026-11-21 (1).zip` with a complete copy; (2) Run `python -m src.data.validation_cli --all --archive-only`; (3) Verify ToN-IoT `src_pkts`/`dst_pkts`/`src_bytes`/`dst_bytes` units in `feature_mapping.yaml`; (4) Unblock `ton` in `configs/experiment_config.yaml` and run `python scripts/run_all.py --experiment E2 --stage all --seeds 3`. |

---

### 6.4 `E3` Data (`unsw -> cic` | UNSW-NB15 $\to$ CIC-IDS2017)

| Aspect | Verified Value / Output | Source / Explanation |
|---|---|---|
| **Direction & Archive** | Source: `UNSW-NB15` (`UNSW_NB15_training-set.csv`, 175,341 rows) $\to$ Target: `CIC-IDS2017` (`MachineLearningCSV.zip`, 200,000 sampled rows) | Both archives verified; UNSW official training CSV used strictly as source. |
| **Feature Set (7*)** | `flow_duration_s`, `fwd_packets`, `bwd_packets`, **`protocol`**, `total_packets`, `packet_rate`, `fwd_bwd_pkt_ratio` | **Bug B1:** `run_gap_evidence.py` loaded `[src]` alone, pulling `protocol` from UNSW even though CIC lacks `Protocol` (`protocol=null` on target). |
| **Gap 1 (Classification)** | **Seed 11:** Acc `80.07%`, Macro-F1 `44.47%`, Recall `0.00%`, FPR `0.27%`, AUC `43.34%`<br>**Seed 22:** Acc `79.57%`, Macro-F1 `44.32%`, Recall `0.01%`, FPR `0.90%`, AUC `39.73%`<br>**Seed 42:** Acc `67.63%`, Macro-F1 `45.61%`, Recall `10.16%`, FPR `18.26%`, AUC `40.17%` | **Mean Macro-F1:** `0.4480 ± 0.0071` (vs within-dataset UNSW `0.9946`). |
| **Gap 2 (Ablations @0.8)** | `A6_D_V` (`0.1607`) < `A2_D_only` (`0.1969`) < `A3_V_only` (`0.2028`) < `A4_U_D` (`0.2371`) < `A1_U_only` (`0.2632`) < `A7_U_D_V` (`0.3295`) < `A5_U_V` (`0.4115`) | `A7_U_D_V` degraded because `V=0.25` on every CIC row (`protocol=null`). |
| **Gap 3 (Selective @0.8)** | `qacs_three_signal`: Risk `0.3295`, Coverage `29.94%`, Accepted FPR `16.84%`<br>`uncertainty_only`: Risk `0.2632`, Coverage `61.20%`, Accepted FPR `12.38%` | Seed-11 coverage collapsed to `4.06%` due to `protocol=null` inflating $R(x)$. |
| **Gap 4 (Attacks, 36 rows)** | Valid Perturbation Rate: **`0.00%`** (`0.0000`) across all 3 seeds & 4 budgets (`invalid_count = 200` to `50,000`, `evasion_rate_valid = 0.0`) | Every single perturbation failed `is_valid_flow()` (`V[0] == 0.0`) because `protocol=null` failed `known_protocol`. |
| **Gap 5 (SHAP, 12 rows)** | `clean_source` (`2000`, `1.000`), `small_noise` (`2000`, `0.9515`), `cross_benchmark` (`2000`, `0.5685`), **`valid_adversarial`: `0` pairs (`NaN`)** | **Incomplete:** 0 valid adversarial flows from Gap 4 → 0 matched pairs (`check_outputs.py` fails). |
| **Gap 6 (XAI Latency)** | `always_on`: `160.92s` (`100%` explained, `698.1 MB` RSS)<br>`risk_triggered`: `107.36s` (`69.7%` explained, `100%` Inspect capture) | Cuts SHAP compute by **33.3%**. |
| **Gap 7 & 8 (Audits/Shift)** | Leakage audits: `3/3` PASS (`0` violations). Mean PSI `1.433–1.579`, Mean KS `0.476–0.482` | Manifests (`E3_s11_2d052cff`, `E3_s22_1797e36d`, `E3_s42_e6336d91`) `completed` (`34` hashes). |
| **Why This Output Came** | 1. **Low Recall & AUC < 0.50:** UNSW training set is `68.09%` attacks while CIC target is `19.71%` attacks (**-48.38 pp prior shift**) with `packet_rate` PSI `2.34`; PortScan (`0/11,306`) & Bot (`0%`) are missed completely.<br>2. **Zero Valid Perturbations & Low Coverage:** **Bug B1** (`protocol=null` failing `known_protocol`). | Verified in `docs/phase2_error_analysis.md`, `attack_results.csv`, and `shap_pair_counts.csv`. |
| **What Next (Fill / Efficient / Retrain / Improve)** | 1. **Fix Gap 5 & B1 (Immediate):** Update `scripts/run_gap_evidence.py` to resolve `pair_features = resolve_common_features(mapping, [src, tgt])` and pass `features_by_dataset`, dropping `protocol` from `E3`.<br>2. **Re-run E3 Only (Efficient):** `python scripts/run_gap_evidence.py --experiments E3 --seeds 11 22 42 --gaps 4 5 6` (set `n_jobs: -1` in `model_config.yaml` on Linux/Colab for speed), then `make_tables.py` & `check_outputs.py`.<br>3. **Improve Accuracy:** Train with source-class-prior / sample-weight adjustment or `SourceQuantileAligner` (`src/data/alignment.py`) to handle the -48.38 pp prior shift and PortScan/DoS rate shift. | Fixes Gap 5 (`check_outputs.py` passes) and restores valid `E3` Gap 2/3/4 metrics. |

---

### 6.5 `E4` Data (`unsw -> ton` | UNSW-NB15 $\to$ ToN-IoT)

| Aspect | Status / Details |
|---|---|
| **Direction & Archives** | Source: `UNSW-NB15` (`valid`) $\to$ Target: `ToN-IoT` (`Data_sets/OneDrive_2026-11-21 (1).zip`, **BLOCKED**) |
| **All Gap Outputs (1–8)** | **Not Executed / Missing** (blocked in `configs/experiment_config.yaml`). |
| **Why This Output Came** | Truncated ToN-IoT archive (1,127 entries listed before error) + unverified ToN packet/byte semantics. |
| **What Next (Fill / Retrain)** | *(Do NOT run now.)* Replace ToN-IoT archive → verify with `validation_cli` → verify `feature_mapping.yaml` → run `E4` (`python scripts/run_all.py --experiment E4 --stage all --seeds 3`). |

---

### 6.6 `E5` Data (`ton -> cic` | ToN-IoT $\to$ CIC-IDS2017)

| Aspect | Status / Details |
|---|---|
| **Direction & Archives** | Source: `ToN-IoT` (**BLOCKED**) $\to$ Target: `CIC-IDS2017` (`valid`) |
| **All Gap Outputs (1–8)** | **Not Executed / Missing** (blocked in `configs/experiment_config.yaml`). |
| **Why This Output Came** | Truncated ToN-IoT archive prevents loading source training flows + unverified ToN packet/byte features (only `flow_duration_s` would currently be common with CIC). |
| **What Next (Fill / Retrain)** | *(Do NOT run now.)* Replace ToN-IoT archive → verify `src_pkts`/`dst_pkts` and `src_bytes`/`dst_bytes` semantics against CICFlowMeter → unblock `ton` → run `E5`. |

---

### 6.7 `E6` Data (`ton -> unsw` | ToN-IoT $\to$ UNSW-NB15)

| Aspect | Status / Details |
|---|---|
| **Direction & Archives** | Source: `ToN-IoT` (**BLOCKED**) $\to$ Target: `UNSW-NB15` (`valid`) |
| **All Gap Outputs (1–8)** | **Not Executed / Missing** (blocked in `configs/experiment_config.yaml`). |
| **Why This Output Came** | Truncated ToN-IoT archive prevents loading source training flows + unverified ToN packet/byte semantics. |
| **What Next (Fill / Retrain)** | *(Do NOT run now.)* Replace ToN-IoT archive → verify `src_pkts`/`dst_pkts` and `proto` semantics against UNSW-NB15 → unblock `ton` → run `E6`. |

---

## 7. Final Consolidated Status & Prioritized Action Plan

### Overall Project Status
- **Codebase & Unit Tests:** **Healthy** (`151 passed, 1 skipped` in `pytest -q`; pushed to `origin/main` at `4a34f06`).
- **Gaps 2–8 Completeness:** **6/7 Gaps (2, 3, 4, 6, 7, 8) filled**; **Gap 5** needs only the `E3` pairwise feature fix (**B1**) and `E3` re-run.
- **Gap 1 Completeness:** **2/6 directions (`E1`, `E3`) filled**; **4/6 (`E2, E4, E5, E6`) blocked** by truncated ToN-IoT archive (**do not execute**).

### Prioritized Execution Order to Declare Gaps 2–8 Complete
1. **[Critical — Code Fix B1]:** Edit [scripts/run_gap_evidence.py](file:///d:/final_year_sample/scripts/run_gap_evidence.py#L245-L256) to compute `pair_features = resolve_common_features(mapping, [src, tgt], allow_unverified=synthetic)` and pass `features_by_dataset` to both `source_data` and `target_data` `load_harmonised_data(...)` calls.
2. **[High — Re-run E3 Only]:**
   ```bash
   python scripts/run_gap_evidence.py --experiments E3 --seeds 11 22 42 --gaps 4 5 6
   ```
3. **[High — Regenerate Tables & Pass Strict Gate]:**
   ```bash
   python scripts/make_tables.py
   python scripts/check_outputs.py
   pytest -q
   ```
   **Completion Condition:** `check_outputs.py` exits with code `0` and `pytest -q` passes with `0` failures.
4. **[Medium — Documentation Sync]:** Update [docs/gap_matrix.csv](file:///d:/final_year_sample/docs/gap_matrix.csv), [docs/traceability.csv](file:///d:/final_year_sample/docs/traceability.csv), and [notebooks/README.md](file:///d:/final_year_sample/notebooks/README.md) with final `E3` numbers, then commit & push to `origin/main`.
5. **[Deferred — Gap 1 Full 6-Pair Completion]:** Only after replacing `Data_sets/OneDrive_2026-11-21 (1).zip` with a verified ToN-IoT archive, run `validation_cli --all --archive-only` and execute `E2, E4, E5, E6`.


---

## 8. Latest Verification Run Log (`2026-12-10`)

Executed commands:
```powershell
python scripts/run_gap_evidence.py --experiments E3 --seeds 11 22 42 --gaps 4 5 6
python scripts/make_tables.py
python scripts/check_outputs.py
pytest -q
```

| Step | Observed Output | Status & Diagnosis |
|---|---|---|
| **`run_gap_evidence.py` (`E3`)** | `[E3 seed=11]` done in `1550.1s` (`Macro-F1=0.4447`, `attack_recall=0.0000`, `FPR=0.0027`, `leakage=PASS`)<br>`[E3 seed=22]` done in `1347.8s` (`Macro-F1=0.4432`, `attack_recall=0.0001`, `FPR=0.0090`, `leakage=PASS`)<br>`[E3 seed=42]` done in `1291.1s` (`Macro-F1=0.4561`, `attack_recall=0.1016`, `FPR=0.1826`, `leakage=PASS`)<br>Wrote `36` attack rows, `12` SHAP rows, `9` XAI latency rows (`E2/E4/E5/E6` skipped as blocked). | **Completed**, but **Bug B1** is still unpatched in `scripts/run_gap_evidence.py`, so `E3` still resumed/ran with `protocol=null`. |
| **`make_tables.py`** | `H1`: `inconclusive (n=4)` \| `H2`: `inconclusive` \| `H3`: `not supported (p=0.6875)` \| `H4`: `supported` (`{25: 0.194, 50: 0.203, 100: 0.203, 250: 0.214}`) \| `H5`: `supported` \| `H6`: `supported` (`always_on=154.7776s vs risk_triggered=87.6878s`) \| `H7`: `supported` (`7` audits `True`) | **Completed** (`exit code 0`). |
| **`check_outputs.py`** | `Evidence completeness FAILED:` **12 errors**, all on Gap 5 `E3/seed={11,22,42}/valid_adversarial` (`0` matched pairs / `0` usable pairs / `fidelity_gap` & `stability_cosine` `NaN`). Gap 4, Gap 6, Gap 7, and all `E1` checks passed. | **Failed** solely due to **Bug B1** (`scripts/run_gap_evidence.py` not patched yet). |
| **`pytest -q`** | `151 passed, 1 skipped, 3 warnings in 21.92s` | **Passed** (`exit code 0`). |


---

## 9. Artifact & Output Inventory + Final Validation Checklist

### 9.1 Project Output & Artifact Inventory
| Directory | Contents & Purpose | Status |
|---|---|---|
| `configs/` | 5 YAML configurations (`constraints`, `dataset_config`, `experiment_config`, `feature_mapping`, `model_config`) | Complete |
| `docs/` | 13 research & phase docs (`DECISIONS.md`, `hypotheses.yaml`, `gap_matrix.csv`, `literature_matrix.csv`, `traceability.csv`, `novelty_note.md`, `paper_outline.md`, `project_audit.md`, `phase2_*`, `phase3_*`) | Complete (sync `gap_matrix`/`traceability` after B1) |
| `notebooks/` | `QACS_IDS_Colab_and_Jupyter.ipynb` (8 cells) & `README.md` | Complete |
| `experiments/` | 56 files across `E1-CW/`, `E1-FE2/`, `E1_baseline_v2/` (frozen bundles & diagnostics) | Complete |
| `models/` | 54 files across `cic_s11/`, `unsw_s11/`, `ton_s11/` (stale), `E1_cic_s{11,22,42}/`, `E3_unsw_s{11,22,42}/` | Complete for E1/E3 |
| `results/tables/` | 41+ CSVs (`main_results.csv`, `main_summary.csv`, `ablation_results.csv`, `selective_results.csv`, `attack_*`, `shap_*`, `xai_*`, `hypotheses_outcome.csv`, `leakage_audit_summary.csv`, `feature_compatibility.csv`) | Complete except `E3` `valid_adversarial` |
| `results/graphs/` | 22+ PNG figures (cross-benchmark, risk-coverage, attacks, SHAP reliability, XAI latency, class distributions) | Complete |
| `results/manifests/` | 6 latest completed E1/E3 manifests (`34` SHA-256 `output_hashes` each) + historical runs | Complete |
| `results/checkpoints/` | Attack checkpoints under `E1/seed_{11,22,42}/` and `E3/seed_{11,22,42}/` | Complete (E3 pending B1 re-run) |
| `results/dataset_audit/` | `archive_integrity.json` & `archive_integrity.csv` | Complete |

### 9.2 Final Validation Checklist (Before Declaring Gaps 2–8 Complete)
- [x] `pytest -q` passes with `0` failures (`151 passed, 1 skipped`)
- [x] `E1` (`cic -> unsw`, seeds `11, 22, 42`) passes all Gap 2–8 checks
- [x] All `7/7` leakage audits pass (`passed=True, n_violations=0`)
- [x] Colab/Jupyter notebook & documentation arranged and pushed to `origin/main` (`4a34f06`)
- [ ] **Fix Bug B1** in `scripts/run_gap_evidence.py` (`features_by_dataset` for `[src, tgt]`)
- [ ] Re-run `python scripts/run_gap_evidence.py --experiments E3 --seeds 11 22 42 --gaps 4 5 6`
- [ ] Re-run `python scripts/make_tables.py` and confirm `python scripts/check_outputs.py` exits with code `0`
- [ ] *(Deferred — Gap 1)* Replace truncated ToN-IoT archive and run `E2, E4, E5, E6`

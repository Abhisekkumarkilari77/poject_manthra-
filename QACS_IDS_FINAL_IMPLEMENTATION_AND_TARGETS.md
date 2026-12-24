# QACS-IDS final implementation, results and targets

**22 December 2026 · Decision for the current deadline**

Use the existing three-dataset CSV experiments as the main cross-benchmark study. Present the CIC and UNSW packet-capture experiments as separate development studies. Stop searching for additional captures for this submission. Keep the original targets in the report so the reader can see exactly which claims the evidence supports.

**1 of 8 gaps is verified: Gap 6, for the 18 frozen CSV models. The other 7 remain open.** Three failed the measured criteria, and four have partial evidence. The full three-family PCAP evaluation is blocked. This is a limitation across several gaps, so it does not add a ninth gap.

## 1. What to submit now

If you have only **30 minutes**, use the existing outputs. No retraining or download is needed to present them.

| Suggested time | Action | File to use |
|---|---|---|
| First 5 minutes | Read the status matrix. Use the same gap labels in the abstract, slides and conclusion. | [Completion matrix](results/final_gap_resolution_v9/FINAL_GAP_COMPLETION_MATRIX.csv) |
| Next 10 minutes | Show the six CSV directions from section 3. Explain why high recall can accompany too many false alarms. | [CSV results by run](results/proposed_gaps/gap1_csv/target_metrics.csv) |
| Next 10 minutes | Show the separate UNSW temporal results and one risk–coverage curve. State that the two evaluation captures came from the same day. | [Output notebook](notebooks/OUTPUT.ipynb) · [UNSW curves](results/final_gap_resolution_v9/unsw_curves.png) |
| Last 5 minutes | Copy the conclusion in section 7 and attach the limitations and test record. | [Scientific report](results/final_gap_resolution_v9/FINAL_SCIENTIFIC_REPORT.md) · [Test report](results/final_gap_resolution_v9/TEST_REPORT.json) |

**Suggested project title:** QACS-IDS — Evaluating Cross-Dataset Intrusion Detection, Selective Prediction and Explanation Reliability

## 2. Current implementation and original targets

| Gap | Current status | Evidence already available | What would close the gap |
|---|---|---|---|
| 1 · Generalization | FAILED | 0/36 CSV checks. Six distinct within-UNSW development evaluations met the numerical classifier limits. | 36/36 registered transfer checks with balanced accuracy ≥65%, attack recall ≥65%, false-positive rate (FPR) ≤20%, no prediction collapse and no leakage. |
| 2 · Risk fusion | FAILED | Pairwise ranking had a mean paired AURC gain of −23.25%. Its 95% lower bound was −45.01%. | At least 10% relative improvement over the strongest single signal, 95% lower bound ≥10%, all six directions meeting the criterion, Holm-adjusted significance and no risk collapse or leakage. |
| 3 · Selective prediction | FAILED | 20/36 historical checks met the operating constraints before the confidence-interval test. Four checks were mathematically infeasible for the frozen classifier. | 36/36 checks. At least 80% coverage with accepted FPR ≤10% and 95% coverage with accepted FPR ≤15%. Preserve automatic recall and meet the registered accepted-recall gain interval. |
| 4 · Robustness | PARTIALLY FILLED | On the 18 frozen CSV models, duration noise passed in 18/18 runs, packet-count noise in 9/18 and both together in 16/18. Clean attack recall reached 50% in only 1/18. See `results/phase_4_6/REPORT.md`. | Repeat matched, valid perturbation tests on every final model and feature contract. Each registered degradation must stay within 5 percentage points. |
| 5 · SHAP reliability | PARTIALLY FILLED | Original signed correctness separation reached 0.05 in 5/18 runs. A separate table reports 9,000 pairs. The cohorts cannot be combined to claim a pass. | 18/18 runs meeting all original conditions, ≥500 unique valid pairs per run, ≥9,000 overall, additivity RMSE ≤0.001, randomization cosine ≤0.50 and correctness separation ≥0.05. |
| 6 · Explanation cost | FILLED (18 CSV models) | Every run saved at least 10% (lowest 15.8%, mean 60.8%) with identical SHAP values, using reuse and a source-recalibrated trigger. Other architectures were not re-run. | Met for the frozen CSV models. Repeat on any other final architecture, including scheduling and screening time. |
| 7 · Leakage prevention | PARTIALLY FILLED | Historical flags reported no failures. Twelve of 18 target cohort hashes were computed after the runs, and previously studied targets cannot establish untouched confirmation. | Document all partitions, selection steps and provenance, verify zero violations, and obtain independent confirmation. |
| 8 · Feature compatibility | PARTIALLY FILLED | Five CIC captures and eight UNSW captures passed the available uniform feature checks. ToN-IoT has processed CSV data only. | Verify the same extraction, feature semantics and ground-truth alignment across all three original capture families. This is blocked with current data. |

Sources include the [registered settings for Gaps 2–5](configs/remaining_gaps.yaml), [original evaluation code](src/evaluation/remaining_gap_gate.py), [replay results](results/final_gap_resolution_v9/replay_gates.json) and [statistical report](results/final_gap_resolution_v9/STATISTICAL_VALIDATION_REPORT.md). Lower area under the risk–coverage curve (AURC) is better. Negative gain means the fusion model performed worse than the control.

## 3. Three-dataset outcomes

The six directed transfers use CIC-IDS2017 (CIC), UNSW-NB15 (UNSW) and ToN-IoT (ToN). Each row averages seeds **11, 22 and 42**. The source cap limits false positives during threshold selection. The last column measures the actual FPR after transfer. Six directions × three seeds × two caps gives 36 individual checks. The averages below are descriptive.

| Run | Train → evaluate | Source FPR cap | Balanced accuracy | Attack recall | Target FPR |
|---|---|---:|---:|---:|---:|
| E1 | CIC → UNSW | 5% | 49.38% | 0.13% | 1.37% |
| E1 | CIC → UNSW | 10% | 48.31% | 0.15% | 3.53% |
| E2 | CIC → ToN | 5% | 57.28% | 26.47% | 11.90% |
| E2 | CIC → ToN | 10% | 61.98% | 37.56% | 13.59% |
| E3 | UNSW → CIC | 5% | 44.71% | 6.56% | 17.13% |
| E3 | UNSW → CIC | 10% | 44.17% | 3.97% | 15.63% |
| E4 | UNSW → ToN | 5% | 41.27% | 2.54% | 19.99% |
| E4 | UNSW → ToN | 10% | 43.02% | 3.56% | 17.53% |
| E5 | ToN → CIC | 5% | 61.80% | 98.15% | 74.54% |
| E5 | ToN → CIC | 10% | 58.46% | 99.54% | 82.61% |
| E6 | ToN → UNSW | 5% | 35.89% | 26.92% | 55.15% |
| E6 | ToN → UNSW | 10% | 32.25% | 32.76% | 68.27% |

**Why the model failed to transfer.** With a 5% source cap, E1 detected just 0.13% of attacks. E5 detected 98.15% but flagged 74.54% of benign flows. A single threshold change cannot be assumed to fix both problems. Test classifier separability before spending time on rejection policies.

[Direction means](results/proposed_gaps/gap1_csv/target_summary.csv) · [Direction inventory](results/v4/reassessment/tables/run_inventory.csv)

### Separate packet-capture evidence

- **CIC-IDS2017.** All five capture hashes matched. Of 2,221,016 flows, 2,086,291 stored labels and feature rows were reproduced. The daily tuple rule excluded 129,688 conflicting and 5,037 unmatched flows. Keep the 1,765 time-based review candidates outside training.
- **UNSW-NB15.** Eight complete captures yielded 315,244 flows. Conservative matching produced 115,958 candidate labels, including 4,705 attacks. Training used captures 1 and 10–12, probability calibration used 13, policy selection used 14, and evaluation used 15–16. After filtering, 15,193 evaluation rows remained. Across six distinct capture–seed results, balanced accuracy was 98.45–99.33%, recall 98.80–100%, and FPR 1.35–2.07%. Both caps selected identical cutoffs. These are same-day results with substantial selection effects.
- **ToN-IoT.** Use the processed network CSV for the CSV comparisons. The partial raw archive contains no verified network capture. No uniform three-family PCAP result can be calculated from the current inputs.
- **Track B.** Keep NetFlow v3 in an appendix. Its E5 seed 42 recall loss of 6.82 percentage points exceeds the robustness margin.

[Mapping audit](results/final_gap_resolution_v9/GROUND_TRUTH_MAPPING_AUDIT.json) · [UNSW alignment](results/final_gap_resolution_v9/unsw_alignment.json) · [UNSW classifier results](results/final_gap_resolution_v9/unsw_classifier.csv)

## 4. Implementation map

These components already exist. The work in section 5 is proposed follow-up work.

| Component | What it does | Entry point |
|---|---|---|
| Orchestration | Inventory, checkpoints, phases, tests, hashes, reports and notebook | [Master runner](scripts/run_final_gap_resolution_v9.py) |
| Data recovery | Checks stored ZIP and ZIP64 members, capture boundaries and NFStream extraction | [Integrity](scripts/v9_integrity.py) · [Recovery](scripts/v9_recover.py) |
| Label alignment | Replays CIC mapping and checks UNSW candidate labels against event records | [CIC](scripts/v9_mapping.py) · [UNSW](scripts/v9_unsw.py) |
| Classifier development | Class-balanced trees, protocol experts, GroupDRO, supervised contrastive learning, covariance alignment and benign anomaly models | [Source trials](scripts/v9_source.py) · [CIC development](scripts/v9_development.py) |
| Prediction audit | Replays CSV risk predictions, masks and signed deletion scores. Tests nested group-disjoint pairwise ranking and single-signal fallback. | [Prediction replay](scripts/v9_replay.py) · [Evidence audit](scripts/v9_evidence.py) |
| Temporal development | Calibrated probabilities, entropy, multi-scale neighbor distance, protocol PCA, class-specific error heads, Mondrian and Pareto selection | [UNSW development](scripts/v9_unsw_development.py) |
| Regression and reporting | Paired timing perturbations, SHAP fidelity and cost, gate files and notebook | [CIC checks](scripts/v9_regression.py) · [UNSW checks](scripts/v9_unsw_regression.py) · [Reports](scripts/v9_report.py) |

## 5. Detailed plan for each open gap

**Do the work in this order if you have time for another research cycle.** Use a new results directory for new candidates. Preserve the v9 baseline, original thresholds and unsuccessful runs.

### Step 1 — Gap 7, establish which results can be trusted

1. Build a run ledger with the dataset version, source and target row IDs, split role, seed, capture or connection group, feature order, preprocessing hash, model hash and threshold.
2. Recover missing cohort hashes only from the exact saved membership and row ordering. Mark any unresolved entry as unknown. Never substitute a hash of a different cohort.
3. Check group overlap, duplicate flows and temporal overlap before fitting. Investigate matching feature signatures separately because two flows can share predictor values.
4. Fit preprocessing, models, calibrators and thresholds on separate source partitions. Hold target labels outside the training and selection code.
5. **Stop rule:** Any unresolved provenance prevents an independent confirmation claim. Previously inspected cohorts remain retrospective evidence.

**Output:** Run-level audit with violations, missing evidence and reuse flags. Start from [row audit](results/final_gap_resolution_v9/row_audit.csv).

### Step 2 — Gap 8, freeze the available feature definitions

1. For each CSV field, document units, direction, packet and byte accounting, missing values and structural zeros. Exclude fields whose meanings cannot be reconciled.
2. Maintain a separate uniform contract for NFStream 6.6.0, 30-second idle timeout, 120-second active timeout and accounting mode 1. Of 37 extracted columns, 35 are eligible predictors. Flow ID and first-seen time are metadata.
3. Assert that directional counts sum to totals and that all eligible values are finite and nonnegative. Exclude IP addresses, capture IDs, labels and connection keys from predictors.
4. **Stop rule:** Publish the CSV compatibility table and the two-family uniform audit separately. With the current availability constraint, leave the three-family uniform gate blocked.

**Output:** Versioned feature dictionary, validation masks and exclusions. See [feature report](results/final_gap_resolution_v9/FEATURE_COMPATIBILITY_REPORT.json).

### Step 3 — Gap 1, rebuild the classifier before tuning rejection

1. Keep the current CSV baseline. On source-development groups, compare a class-balanced tree model, protocol experts and a benign anomaly model using the same eligible feature set and split IDs.
2. Test whether a denoising autoencoder improves the tree model when its score is included in a separately labelled extension. Fit it on source benign rows only. Record convergence and use a source-only stopping rule. Its earlier 5/6 feasible CIC thresholds were optimistic bounds obtained using held-day labels.
3. For each seed, compute the source validation ROC curve. At each registered cap, choose the highest-recall feasible threshold with deterministic ties. Record collapse and class support.
4. Freeze the selected model and cutoffs. Evaluate the six CSV directions once per fixed design. Save predictions and confusion matrices. Use the same historical targets only for retrospective comparison.
5. **Stop rule:** If source validation cannot meet the thresholds, document failure and revisit representation or labels. Do not tune against target errors.

**Output:** 36 rows with balanced accuracy, attack recall, FPR, collapse and provenance. This is the highest-priority AI experiment if time permits.

### Step 4 — Gap 2, test whether three signals help

1. Generate source out-of-fold errors with connection or capture groups kept intact. Use inner folds for model choices and outer folds for an unbiased source-development estimate.
2. Compare uncertainty (U), domain distance (D), benign consistency (V), all three pairs, equal weights and learned fusion. Keep additional features and conditional heads separate.
3. Inspect pairwise correlations and the change in AURC when each signal is removed. Select a fallback from source data only. A fallback to one signal cannot establish a three-signal gain.
4. Run the unchanged evaluate_gap2 function. Pair each run with its strongest single-signal control. Report relative gains, six direction means, the clustered 95% interval and Holm-adjusted tests.
5. **Stop rule:** Retain the strongest source-selected baseline for comparison if fusion fails. The current ranking trial misses the target in all six directions.

**Output:** [Risk ablation format](results/final_gap_resolution_v9/ABLATION_STUDY_RESULTS.csv) and registered gate JSON.

### Step 5 — Gap 3, reject only when the classifier permits it

1. Compute an exact oracle certificate for each frozen classifier at both required coverage levels. If the minimum false positives that must be rejected exceed the rejection budget, return to Step 3.
2. On feasible source folds, compare uncertainty-only, class-specific Pareto thresholds and Mondrian singleton acceptance. Process equal risk scores as a group.
3. Check actual coverage, accepted FPR, automatic recall over **all attacks**, and recall among accepted attacks. Record undefined denominators.
4. Run evaluate_gap3 unchanged and independently verify the actual minimum coverage. Compare accepted-recall gain against uncertainty-only using the registered interval.
5. **Stop rule:** A policy that improves accepted recall by referring true positives for inspection fails the zero automatic-recall-loss requirement. The within-UNSW trials passed 0/24 joint policy checks.

**Output:** [Oracle certificates](results/final_gap_resolution_v9/INFEASIBILITY_CERTIFICATES.json), 36 operating checks and both recall intervals.

### Step 6 — Gap 4, repeat robustness tests on the selected model

1. Reuse the registered mild-noise conditions and at least 200 valid matched pairs per required condition. Preserve directional totals and structural zeros.
2. Compare clean and perturbed predictions on the same rows. Report balanced accuracy loss, recall loss and FPR increase by protocol, direction and seed.
3. Bootstrap whole captures where support permits. Two adjacent UNSW captures offer only four ordered resampling possibilities, so the interval is descriptive.
4. **Stop rule:** Flag every degradation above five percentage points. Keep the original CSV pass and the separate Track B failure visible.

**Output:** Paired deltas, valid-pair counts, uncertainty bounds and the worst run for each metric.

### Step 7 — Gap 5, retain the original explanation cohort

1. Verify unique row IDs and pair counts within every run and condition. Keep the original signed deletion metric and background fixed for the main comparison.
2. Report correct and incorrect group sizes before computing separation. The UNSW samples had only 6, 9 and 12 errors. The implementation requires at least 20 in each group for this analysis.
3. If more eligible rows exist, predefine a larger natural cohort before inspecting correctness. Report it separately. Do not generate errors or remove difficult examples.
4. Compare path-dependent and interventional TreeSHAP, source backgrounds, class-specific fidelity, additivity and randomization. Bootstrap groups and publish all results.
5. **Stop rule:** Insufficient support is unidentifiable. Keep missing values explicit and avoid counting them as passes.

**Output:** [SHAP replay](results/final_gap_resolution_v9/shap_replay.csv) and [UNSW explanation checks](results/final_gap_resolution_v9/unsw_shap.csv).

### Step 8 — Gap 6, measure the full cost of selective explanations

1. Profile the trigger on independent source validation data. The UNSW trigger selected 1,404 of 1,500 rows, leaving little room for savings.
2. Compare full, triggered, batched and cached explanations. Include screening, lookup and scheduling time. Cache keys must distinguish model, preprocessing, explainer, background and input.
3. Repeat warmed runs on the same machine. Report median and tail latency, peak memory, trigger rate, savings and attribution differences on selected rows.
4. **Stop rule:** Claim the efficiency target only when the required fidelity also holds. State explicitly what is unknown for skipped rows.

**Output:** Per-model timing and fidelity tables. Preserve slower and unsuccessful configurations.

## 6. Running the existing implementation

From the project root in the existing Python environment, choose only what you need.

| Purpose | PowerShell command |
|---|---|
| Open existing results without recomputing | Use the linked report and notebook in section 1 |
| Rebuild the report and notebook from saved artifacts | `python scripts/run_final_gap_resolution_v9.py --report-only` |
| Run the current tests | `python -m pytest -q tests` |
| Resume the full local workflow when time permits | `python scripts/run_final_gap_resolution_v9.py --resume` |

The full workflow can take substantial time and returns a nonzero status if archived checks fail. It does not download captures. The [test record](results/final_gap_resolution_v9/TEST_REPORT.json) shows 257 current tests passed and 11 skipped. Seven archived checks failed in the workspace. V7 and V8 passed separately with the [historical notebook exports](results/final_gap_resolution_v9/release_replay/verification.json). The original failures remain visible.

## 7. Conclusion for the final report

> We evaluated QACS-IDS across CIC-IDS2017, UNSW-NB15 and ToN-IoT using six directed CSV transfers. None of the 36 transfer checks met all registered classifier criteria. A separate chronological evaluation on two recovered UNSW captures achieved 98.45–99.33% balanced accuracy. That result applies to selected same-day flows. It does not establish cross-dataset generalization. Historical CSV robustness tests passed within their evaluated scope. Risk fusion, selective recall preservation and explanation reliability remain unresolved. Missing original captures and incomplete cohort provenance limit full validation. We report these findings as a retrospective evaluation with one gap verified for the frozen CSV models and partial experimental support across four.

**Final decision:** Submit the verified results and limitations now. If one more experiment is possible, prioritize a leakage-audited, source-only classifier comparison. Keep the existing acceptance criteria unchanged.

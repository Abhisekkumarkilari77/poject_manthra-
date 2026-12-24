# QACS-IDS: full project analysis, unfilled gaps, reasons and solutions

**24 December 2026 · branch `final-gap-resolution`**

## 1. Short answer

**One gap is filled: Gap 6, for the 18 frozen CSV models.** Three failed and four are partly done. Gap 8 is also blocked by missing data.

| Gap | Topic | Real status | Main reason it is not filled | Can you fix it with the data you have? |
|---|---|---|---|---|
| 1 | Cross-dataset detection | **Failed**, 0/36 | The meaning of the features flips between datasets | No. Target labels help (up to 26/36), but not all checks pass |
| 2 | Three-signal risk fusion | **Failed**, −24.1% (needs +10%) | V now works, but fusion trusts U, which is misleading after transfer | Unlikely before Gap 1 improves |
| 3 | Selective prediction | **Failed** | Weak classifier and a very strict rule | Only after Gap 1 |
| 4 | Robustness to noise | **Partial** | Passes duration noise, fails some packet-count noise | Not until the classifier is better |
| 5 | SHAP reliability | **Partial**, 5/18 runs | Wrong predictions are explained as strongly as right ones | Only after Gap 1, not guaranteed |
| 6 | Explanation cost | **Filled**, 18/18 runs | None for the 18 CSV models | Done |
| 7 | Leakage prevention | **Partial** | Audited only after the runs; no unseen target data | Mostly. Independent proof needs new data |
| 8 | Feature compatibility | **Partial / blocked** | UNSW archive is cut off and ToN-IoT has no PCAP | No, needs a download |

**Fix order:** 7 → 8 → 1 → 2 → 3 → 5, then repeat 4 and 6 if the model changes. Gaps 2, 3 and 5 all depend on the Gap 1 classifier.

### Fixed on 24 December 2026

Your status files used to disagree: some marked Gaps 4, 6, 7 and 8 as filled. They now all show the statuses above.

| Fixed | What changed |
|---|---|
| Status files | Both completion matrices, the [research gap report](results/FINAL_RESEARCH_GAP_REPORT.md), the targets document and the Gap 7 audit agree |
| Gaps 6 and 7 | Status is calculated from the data, no longer typed in |
| Gap 3 | Threshold bug and a reversed inequality in the NP check fixed; results regenerated |
| Gap 2 | Ties broken randomly, constant signals reported; results regenerated |
| Output notebook | Setup cell added; it runs from top to bottom |
| Tests | 8 new tests guard these fixes |

The previous files are kept in `results/tables/remediated_gaps_v2/prior/before_status_fix_20261224/`. Older version folders and their reports keep their original wording as history. **Those fixes changed no gap to filled.** The Gap 4 and 6 run below came afterwards.

### Added later: Gap 4 and 6 run, and a trigger bug

The [Gap 4 and 6 report](results/phase_4_6/REPORT.md) has the details. While building it, a serious bug appeared: `results/v3/gap1/run_v3_gap1.py` passed two inputs in swapped order, so the explanation trigger was almost off in 12 of your 18 models. Predictions are not affected. Older results that used those models' risk score or trigger may be.

### Phase 1: bytes, V and sealed labels

The [Phase 1 report](results/phase1_open_gaps/REPORT.md) has the details. No gap status changed.

- **Gap 8:** raw byte columns use different units. A conversion to IP bytes is now confirmed for TCP and UDP.
- **Gap 2:** V now works in all 18 runs, but fusion still loses to the best single signal (−24.1%).
- **Gap 7:** target labels can be sealed until all outputs are locked, and a planted leaked row is caught.

### Gap 1 retry with matched bytes

The [Gap 1 retry report](results/gap1_bytes/REPORT.md) has the details. **Still 0/36.** Bytes improved the models on their own source data but lowered target AUC in all six directions.

### Raw files deleted

On 24 December 2026, nine raw files (66.0 GB) not needed by the updated system were deleted: `TON-IOT.zip`, the five CIC captures and the three NF v3 archives. The [list](results/audit/deleted_datasets_20261224.json) gives sizes, and fingerprints for all but `TON-IOT.zip`. Saved results are unchanged. Extracting the CIC captures again, the Track B runs and the ToN byte check would need new downloads.

## 2. How this was checked

- **Read in full:** the core system, U/D/V signals, gate code, leakage code, the Gap 1, 2, 3 and 5 remediation scripts, configs and final reports.
- **Checked by purpose, size, imports and tests:** every other Python file in `src`, `scripts` and `tests` (Appendix A).
- **Checked by inventory and summary only:** result folders, saved models and notebooks. I did not review thousands of generated files line by line.
- **New checks** are marked **[new]**. They read existing data and changed no project file. They use target labels to diagnose problems, so they are not new gate results.

**Tests (after all changes):** 292 passed and 12 were skipped in `tests/`. In the archived suites 75 passed and **7 failed**, the same seven already recorded in your test report. Passing tests show that the code runs correctly. They do not show that a research gap is closed.

## 3. What the project does

```
CSV flows → shared features → frozen source model → attack probability
                                     │
              U (uncertainty) + D (distance from source) + V (validity)
                                     │
                              risk score R
                     ┌───────────────┴───────────────┐
               low: accept                    high: send to analyst
                                              + SHAP explanation
```

It trains on one dataset and tests on another, in six directions with seeds 11, 22 and 42 (18 runs):

| Run | Train → test | Run | Train → test |
|---|---|---|---|
| E1 | CIC → UNSW | E4 | UNSW → ToN |
| E2 | CIC → ToN | E5 | ToN → CIC |
| E3 | UNSW → CIC | E6 | ToN → UNSW |

**What is good:** source-only fitting, checksummed inputs, fixed gates, group-aware splits, and failed results that were kept.

## 4. Each gap: what is missing, why, and the solution

### Gap 1 · Cross-dataset detection — FAILED

**Target:** 36/36 checks with balanced accuracy ≥65%, recall ≥65% and false-positive rate (FPR) ≤20%. **Result: 0/36.**

**Why it is not filled**

1. **No threshold can fix it. [new]** I tried every possible threshold on the saved scores, even using the target labels. Only 1 of 18 direction-seed runs (E2, seed 11) had any threshold that passes.

   | Run | ROC-AUC range | Best recall at FPR ≤20% | Meaning |
   |---|---|---|---|
   | E1 | 0.33–0.44 | 6–24% | Ranking reversed |
   | E2 | 0.72–0.80 | 48–65% | Useful, just short |
   | E3 | 0.38–0.50 | 1–12% | Reversed or random |
   | E4 | 0.33–0.41 | 2–7% | Reversed |
   | E5 | 0.74–0.79 | 59–63% | Useful, just short |
   | E6 | 0.24–0.31 | 7–9% | Strongly reversed |

   An AUC below 0.5 means attacks are scored as *safer* than normal traffic.

2. **Attacks look opposite in different datasets. [new]**

   | Flows with no reply packets | Attacks | Normal |
   |---|---:|---:|
   | UNSW | 66% | 17% |
   | ToN-IoT | 25% | **64%** |

   A model trained on UNSW learns "no reply means attack". In ToN-IoT that is usually normal traffic.

3. **The features are not useless.** Trained and tested inside one dataset, the same features reach AUC 0.90–0.99 **[new]**. The main problem is the change between datasets.
4. **Few shared features.** Only duration, two packet counts, protocol and values derived from them are used. As a result, 21–43% of rows share identical features with a row of the opposite label **[new]**.
5. **Class balance differs.** Attacks are 20% of CIC, 55% of UNSW and 96% of ToN.
6. **Work left unfinished.** [csv_final_study.py](scripts/csv_final_study.py) has no saved output (its folder is empty). [run_gap1_v11.py](scripts/run_gap1_v11.py) stopped after screening with one seed and 10,000 rows per dataset.

**Solution**

*Option A, done: the few-label experiment.* See [the full result](results/fewshot_gap1/REPORT.md). The best setting, 2,000 randomly labelled target flows with no source data, passed **26/36**. With 500 labels the best was 18/36. No setting passed all 36, and adding source data did not help.

My earlier quick test (8 of 9 cases at 500 labels) was too optimistic and is replaced by this result. Report this as a separate few-shot study. It does not change the zero-shot 0/36.

*Option B, done: zero-shot retry with matched bytes.* [The result](results/gap1_bytes/REPORT.md) is **0/36**, and no threshold could pass any check. The byte features also change meaning between datasets. In addition, CIC has no UDP attacks in this sample, while about 47% of the UNSW target attacks are UDP.

*What is left:* no zero-shot option worth trying on these three targets. Report the negative result with its causes, and use the few-label study as the practical answer.

**Do not** flip the scores after seeing the target labels. That is leakage.

---

### Gap 2 · Three-signal risk fusion — FAILED

**Target:** fusion at least 10% better than the best single signal in every direction, with the 95% lower bound also ≥10%. **Latest result, with a working V: −24.1%, lower bound −41.5%** (old V: −16.0%).

**Why it is not filled**

1. **The original V was almost always zero. Replaced in Phase 1. [new]** It was constant in 12 of 18 target runs. In the other 6 (CIC as target) it fires on just 8 of 200,000 flows. The cause is in [constraints.yaml](configs/constraints.yaml):

   | Rule | What happens |
   |---|---|
   | Duration and counts ≥ 0 | Broken by only 8 flows with negative duration, all in CIC |
   | `packet_rate >= 0` | Always true, since it comes from the two above |
   | Bytes ≥ 0, bytes ≥ packets | **Skipped**, no byte columns |
   | Known protocol | **Skipped**, no protocol column |

   [ConstraintValidator](src/defense/constraints.py) skips rules with missing columns. It now has `skipped_rules()` to list them.

2. **U is misleading after transfer. [new]** In 10 of 18 runs, ranking by U was worse than ranking at random. The model is confidently wrong.
3. **Fusion trusts the wrong signal.** On source data U looks best, so it gets 85–99.98% of the weight. That choice does not hold on the target.
4. **Tie-handling problem, now fixed. [new]** [remediate_gap2_fusion.py](scripts/remediate_gap2_fusion.py) ranked a constant V by file row order. With random ties the fusion result moved from −18.5% to −16.0%, so the verdict is the same.

**Solution**

1. Done: [size_consistency.py](src/defense/size_consistency.py) is active in 18/18 runs and is the best single signal in 10. Fusion ignores it, because V looks useless on source data.
2. Require `three_signals_active: true` in `gap2_v2_gate.json` before claiming three-signal fusion. It is `false` for the old V and `true` in the Phase 1 gate.
3. Next: choose weights using **simulated shift inside the source**: hold out one day or attack family, and fit weights on that error.
4. Use the project's `aurc()` in [risk_fusion.py](src/defense/risk_fusion.py) in any new script, because it breaks ties randomly.
5. Rerun `evaluate_gap2` unchanged after the Gap 1 classifier is final.

**Expectation:** steps 1–4 make the test valid. They may still not reach +10%, because earlier PCA versions also failed. If so, report "fusion does not beat the best single signal under shift", which is a valid finding.

---

### Gap 3 · Selective prediction — FAILED

**Target:** 36/36 checks. Accepted FPR ≤10% at 80% coverage and ≤15% at 95%, with no loss of automatic recall. **Result:** 20/36 historically, before the recall interval test. The corrected latest version meets the coverage and FPR limits in 28/36, but selects nothing (see below).

**Why it is not filled**

1. **Some cases are impossible.** In 4 of 36, even a perfect reject rule cannot meet the FPR limit with this classifier.
2. **The latest version had a bug, now fixed. [new]** It returned the *strictest* valid threshold and accepted only 0.05–25% of flows. Its 0/36 result was wrong.
3. **The corrected result is still not selective prediction. [new]** 28/36 checks meet the coverage and FPR limits, but **all 28 accept essentially 100% of flows**. Nothing is being selected. Of the other 8, four are impossible, three miss the limits on the target, and one could not be certified on source data.
4. **The recall rule is extremely strict.** The allowed loss is 0.0. Sending even one correctly detected attack to an analyst counts as a failure.

**Solution**

1. Done: threshold corrected, loss measured on normal flows only, tests added.
2. Next: choose the threshold for a **fixed coverage** (80% and 95%) on source data, so the policy has to select.
3. Fix Gap 1 first, then rerun. Thresholds cannot repair a reversed classifier.
4. Keep the strict gate. Add a **second, separately named** metric fixed in advance: *system recall* = attacks auto-detected + attacks sent to an analyst. This matches how an analyst queue works.
5. Report coverage next to every pass, so that "accept everything" is visible.

---

### Gap 4 · Robustness — PARTIAL

**Target:** each loss under mild noise ≤5 points. **Result on the 18 frozen CSV models:**

| Noise | Runs passing |
|---|---:|
| Duration ±5% (the registered condition) | 18/18 |
| Packet counts | 9/18 |
| Both together | 16/18 |

**Why it is not filled**

1. Packet-count noise breaks the limit. Worst upper bounds: balanced accuracy 8.9, recall 9.6, false-alarm increase 13.0 points.
2. The models detect few attacks even without noise: clean attack recall reaches 50% in only 1/18 runs.
3. Separate Track B data also fails once (recall falls 6.82 points).

**Solution:** get a better classifier first (Gap 1). Then, if needed, add the same noise to **source training rows only** and rerun this test once.

---

### Gap 5 · SHAP reliability — PARTIAL

| Requirement | Result | Met? |
|---|---|---|
| ≥500 pairs per run | 500 | Yes |
| Additivity error ≤0.001 | about 5 × 10⁻¹⁴ | Yes |
| Randomisation cosine ≤0.50 | 0.31 | Yes |
| Correct − incorrect gap ≥0.05 | **5/18 runs** | **No** |

**Why it is not filled**

1. **The result follows the transfer direction.**

   | Runs | Separation |
   |---|---|
   | E1, E2 | Positive (0.03 to 0.14) |
   | E5 | Near zero (−0.02 to 0.04) |
   | E3, E4, E6 | **Negative in every seed** (−0.05 to −0.22) |

   In E3, E4 and E6 the explanation is *stronger* when the model is wrong. SHAP describes the model faithfully, but the model is confidently wrong.

2. Changing the SHAP method did not help. Path-dependent and interventional versions both pass 5/18.
3. The randomisation result depends on the control. The newer absolute-cosine check gives 0.52–0.80, above 0.50 in all 18 runs. The two checks are built differently, so report both.
4. Interventional SHAP exceeds the 0.001 error limit in 8 of 18 runs. Keep path-dependent SHAP as the main method.

**Solution**

1. Rerun on the improved Gap 1 model, with the same cohort rule and metric.
2. Report predicted-attack and predicted-normal flows separately, using [conditional_separation.py](src/explainability/conditional_separation.py).
3. Require at least 20 correct and 20 incorrect rows, otherwise mark "undefined".
4. If it still fails, state: "SHAP fidelity does not show whether a prediction is correct under dataset shift". Do not remove difficult rows to raise the score.

---

### Gap 6 · Explanation cost — FILLED (18 frozen CSV models)

**Result:** every run saves at least 10% (lowest 15.8%, average 60.8%), screening time included, with explanations identical to direct SHAP.

**How:** the trigger was recalibrated on source data, and identical flows are explained once.

**Say this with it**

1. Both parts help: reuse alone saves ≥10% in 17/18 runs, and the trigger adds ≥10% more in 16/18. In E3 seed 11 almost all of it is reuse.
2. Reuse depends on the batch size (500 flows here).
3. Only the CSV Random Forests were tested. Repeat it for any other final model.

---

### Gap 7 · Leakage prevention — PARTIAL

**Good news:** no recorded violation, and source groups are separate in all 18 runs.

**Why it is not fully filled**

1. The "filled" status was fixed text in [run_csv_gaps_completion.py](scripts/run_csv_gaps_completion.py). It is now calculated, and a retrospective audit can be "partially filled" at most.
2. For 12 of 18 runs the target hash was created **afterwards**. That proves what the data is now, not what was used then.
3. [leakage.py](src/utils/leakage.py) trusts a role label such as `source_val`. Code that calls `model.fit()` directly bypasses it, and newer scripts do this. The new [label_vault.py](src/utils/label_vault.py) stops both, for scripts that use it.
4. The same target sets were studied many times across versions, so they are no longer unseen. There are only 4 distinct target cohorts for 18 runs.

**Solution**

1. Done: status is calculated from the 18 run records.
2. Save row IDs, split, model and threshold hashes **before** opening target labels. `csv_final_study.py` already does this well, so reuse its pattern.
3. Done: a test plants one leaked row and the audit catches it.
4. For independent proof, use one dataset never touched before, once, after freezing everything. Until then say "no leakage found in a retrospective audit".

---

### Gap 8 · Feature compatibility — BLOCKED / PARTIAL

**Why it is not filled**

| Data | State |
|---|---|
| CIC-IDS2017 PCAP | All 5 days extracted |
| `UNSW-NB15.zip` | **Cut off** inside `17.pcap`; 8 captures recovered |
| `TON-IOT.zip` | **Cut off**; no network PCAP found |
| ToN-IoT processed CSV | Complete, but CSV only |

1. The three CSV sets were made by different tools (CICFlowMeter, Argus/Bro, Zeek). Only 4 of 43 NetFlow fields match exactly; 2 need a byte conversion, 13 are approximate and 24 are missing.
2. Byte columns use different units: CIC and ToN-IoT `src_bytes` count payload, UNSW counts IP bytes. The parity table called them "EXACT_MATCH"; it is now corrected.
3. Drive D has about 21 GB free. Your report puts the full UNSW collection near 100 GB.
4. Track B does not replace this. Its "CIC" is **CSE-CIC-IDS2018**, not CIC-IDS2017.

**Solution**

1. Done: [ip_bytes.py](src/data/ip_bytes.py) converts all three to IP bytes, exact for UDP and within 0–6 bytes per packet for TCP.
2. *With a download:* get individual captures for UNSW and ToN-IoT from the official pages instead of whole archives. Extract one at a time, save the features, then delete that temporary capture.
3. Extract all three with the same NFStream settings already in [flows.py](src/proposed/flows.py), then rerun E1–E6.
4. *If you cannot download:* call it "blocked by data availability" and keep the CIC and UNSW studies separate.

## 5. Features and code still missing

| Item | State | Action |
|---|---|---|
| Working V signal | Built, active in 18/18 runs | Fusion must learn to use it, see Gap 2 |
| `csv_final_study.py` | No saved output | Run once, or remove from claims |
| Gap 1 V11 | Screening only, 1 seed, mixed byte units | Abandoned. Replaced by `run_gap1_bytes.py` (0/36) |
| Few-shot adaptation | Built, 26/36 at best | Report as a separate study |
| Explanation reuse | Built, in `run_phase_4_6.py` | Use it in the final pipeline |
| Six-direction attack table `attack_results.csv` | Missing from `results/tables`; causes 7 of the 12 skipped tests | Link V6 results or regenerate |
| Independent external test | Not started | Needs new data |
| Notebook errors | [Colab notebook](notebooks/QACS_IDS_Colab_and_Jupyter.ipynb) cell 3 (tests failed when it was last run) | Restart and run all |
| Archived tests | 7 failures: 4 from files changed or added since old locks, 2 missing notebook files, 1 missing p-values | Document, do not rewrite old locks |
| Uncommitted work | V9 results, 13 `v9_*` scripts and other files are untracked | Commit the scripts; keep large caches out of Git |

**Cleanup:** several modules in `src` are not imported by any other source or script: `alignment.py`, `stratified_sampling.py`, `track_b_mapping.py`, `track_b_validation.py`, `ensemble.py` and `hybrid/downstream.py`. Use them or list them as experimental.

## 6. Action plan

| Step | Work | Closes or improves |
|---|---|---|
| 1 | **Done:** status files agree, fixed "FILLED" text removed | Credibility, Gap 7 |
| 2 | **Done:** Gap 2 and 3 bugs fixed with tests. **Done:** working V. **Still to do:** source-shift weights | Validity of 2 and 3 |
| 3 | **Done:** byte meanings settled | Gap 8, input to Gap 1 |
| 4 | **Done:** few-shot experiment | Separate Gap 1 evidence, not a pass |
| 5 | **Done:** zero-shot retry with matched bytes, 0/36. No better model to freeze, so Gaps 2, 3 and 5 are not rerun | 1 |
| 6 | **Done for the current models:** noise and cost tests. Repeat if the model changes | 4, 6 |
| 7 | Get missing captures if possible | 8, full Gap 1 |

**If the deadline is very close,** submit the honest result as it is now.

## 7. Text you can use in your report

> QACS-IDS was tested on six transfers between CIC-IDS2017, UNSW-NB15 and ToN-IoT. No zero-shot transfer check met all targets (0/36). Analysis showed that the relationship between flow features and attacks reverses between datasets, giving ROC-AUC below 0.5 in four of the six directions, so threshold tuning cannot solve the problem. Adding byte features, converted to one confirmed unit, improved source validation but lowered target ROC-AUC in all six directions. The original validity signal was almost inactive. A replacement based on packet size worked in every run, but fusion weights learned on source data did not carry over to the target. Predictions were stable under 5% duration noise in all 18 runs, but not under all packet-count noise, and attack recall was low. Explaining only flagged flows and reusing identical explanations cut SHAP time by at least 10% in every run (61% on average). Complete packet-level validation was not possible because original captures were missing.

---

## Appendix A. Every Python file

"Used by" counts direct imports from other source files or scripts, then from tests. Scripts normally show 0 because they are started from the command line. Loader code inside `results/` is not counted.

Added after this analysis: `scripts/run_fewshot_gap1.py`, `scripts/run_phase_4_6.py`, `src/evaluation/phase_gates.py`, `tests/test_fewshot_gap1.py`, `tests/test_phase_4_6.py`, `src/data/ip_bytes.py`, `src/defense/size_consistency.py`, `src/utils/label_vault.py`, `scripts/run_phase1_bytes.py`, `scripts/run_phase1_gap2.py`, `tests/test_phase1_open_gaps.py`, `scripts/run_gap1_bytes.py` and `tests/test_gap1_bytes.py`.

### `src/attacks` (6 files)

| File | Lines | Used by (code + tests) | Purpose |
|---|---:|---:|---|
| [attack_checkpoint.py](src/attacks/attack_checkpoint.py) | 148 | 2 + 1 | Attack checkpoint manager with resume support and hash verification (Gap 4). |
| [attack_evaluation.py](src/attacks/attack_evaluation.py) | 203 | 6 + 2 | Shared perturbation primitives, query accounting, and attack grid runner (Gap 4). |
| [label_attack.py](src/attacks/label_attack.py) | 88 | 1 + 2 | Label-only query-limited black-box attack (Gap 4). |
| [query_budget.py](src/attacks/query_budget.py) | 98 | 6 + 3 | Strict query-budget manager for black-box attack accounting (Gap 4). |
| [score_attack.py](src/attacks/score_attack.py) | 84 | 1 + 2 | Score-based query-limited black-box attack (Gap 4). |
| [transfer_attack.py](src/attacks/transfer_attack.py) | 178 | 1 + 1 | Transfer-based black-box attack using a source-only MLP substitute (Gap 4). |

### `src/data` (14 files)

| File | Lines | Used by (code + tests) | Purpose |
|---|---:|---:|---|
| [alignment.py](src/data/alignment.py) | 90 | 0 + 0 | Source-only domain alignment to reduce cross-dataset feature shift. |
| [feature_mapping.py](src/data/feature_mapping.py) | 261 | 13 + 4 | Semantic cross-dataset feature mapping and compatibility checks (Phases 4 & 8). |
| [feature_mapping_cli.py](src/data/feature_mapping_cli.py) | 63 | 0 + 0 | CLI entrypoint for Phase 4/8 feature semantic compatibility audit. |
| [ingestion.py](src/data/ingestion.py) | 417 | 4 + 1 | Memory-efficient dataset ingestion and SHA-256 manifest builder (Phase 3). |
| [pcap_inventory.py](src/data/pcap_inventory.py) | 70 | 1 + 0 | Read-only PCAP & archive inventory for Uniform Resolution Phase 0A. |
| [preprocessing.py](src/data/preprocessing.py) | 405 | 8 + 5 | Source-fitted frozen preprocessing & leakage-safe splitting (Phase 4 & Gap 7). |
| [stratified_sampling.py](src/data/stratified_sampling.py) | 120 | 0 + 1 | Attack-category stratified sampling for CIC-IDS2017 and other datasets. |
| [synthetic.py](src/data/synthetic.py) | 114 | 3 + 3 | Synthetic multi-domain network flow generator for CI and rapid pipeline verification. |
| [track_b_loader.py](src/data/track_b_loader.py) | 62 | 2 + 1 | Track B dataset discovery and loading (NetFlow v2 CSV/Parquet/ZIP). |
| [track_b_mapping.py](src/data/track_b_mapping.py) | 30 | 0 + 0 | Feature mapping and leakage-exclusion helpers for Track B NetFlow v2. |
| [track_b_validation.py](src/data/track_b_validation.py) | 33 | 0 + 0 | Track B validation checks (schema, labels, duplicates, finite values). |
| [uniform_ground_truth.py](src/data/uniform_ground_truth.py) | 121 | 3 + 1 | Phase 2 (Gate B): Deterministic bidirectional 5-tuple ground-truth mapping for CIC-IDS2017 NFStream flows. |
| [validation.py](src/data/validation.py) | 132 | 1 + 2 | Dataset quality checks and class-distribution plotting (Phase 3). |
| [validation_cli.py](src/data/validation_cli.py) | 149 | 0 + 0 | CLI entrypoint for archive verification and bounded dataset quality checks. |

### `src/defense` (24 files)

| File | Lines | Used by (code + tests) | Purpose |
|---|---:|---:|---|
| [conformal_pareto_policy.py](src/defense/conformal_pareto_policy.py) | 21 | 4 + 1 | Frozen Conformal + Pareto selective prediction policy (Gap 3). |
| [conformal_sets.py](src/defense/conformal_sets.py) | 55 | 2 + 1 | Class-conditional split conformal prediction sets (Gap 3). |
| [constraints.py](src/defense/constraints.py) | 192 | 4 + 2 | Feature constraint validator V(x) and hard-invalidity flags (Gaps 2 & 4). |
| [domain_score.py](src/defense/domain_score.py) | 106 | 3 + 1 | Domain unfamiliarity signals D(x): k-NN distance and optional Autoencoder (Gap 2). |
| [joint_risk/__init__.py](src/defense/joint_risk/__init__.py) | 28 | 0 + 0 | JCRS — Joint Class-Conditional Risk Learning and Safety-Constrained Selective Prediction. |
| [joint_risk/adaptive_risk_gate.py](src/defense/joint_risk/adaptive_risk_gate.py) | 64 | 2 + 0 | J4: Source-Only Adaptive Baseline Protection Gate. |
| [joint_risk/conditional_risk_heads.py](src/defense/joint_risk/conditional_risk_heads.py) | 102 | 3 + 0 | J2: Class-Conditional Error Risk Estimator (ERR, FP, and FN Heads). |
| [joint_risk/conformal_risk_control.py](src/defense/joint_risk/conformal_risk_control.py) | 53 | 2 + 0 | J5: Class-Conditional Conformal Risk Control (C01..C06). |
| [joint_risk/exact_pareto.py](src/defense/joint_risk/exact_pareto.py) | 29 | 2 + 0 | J6: Exact Safety-Constrained Discrete Pareto Prefix Optimization. |
| [joint_risk/feasibility_certificate.py](src/defense/joint_risk/feasibility_certificate.py) | 71 | 9 + 1 | J6: Exact Mathematical Feasibility Certificate for Gap 3 Selective Policies. |
| [joint_risk/group_dro_fusion.py](src/defense/joint_risk/group_dro_fusion.py) | 67 | 2 + 0 | J4: GroupDRO Worst-Group Robust Risk Fusion. |
| [joint_risk/joint_loss.py](src/defense/joint_risk/joint_loss.py) | 65 | 1 + 0 | Differentiable Joint Training Loss for Gap 2 + Gap 3. |
| [joint_risk/joint_risk_pipeline.py](src/defense/joint_risk/joint_risk_pipeline.py) | 350 | 2 + 0 | JCRS Unified Pipeline for a single frozen bundle (J00..J17). |
| [joint_risk/multiview_consistency.py](src/defense/joint_risk/multiview_consistency.py) | 178 | 2 + 0 | J1: Multi-View Consistency Engine (V1..V7) with source-ECDF normalization. |
| [joint_risk/pairwise_ranking.py](src/defense/joint_risk/pairwise_ranking.py) | 91 | 3 + 0 | J3: Differentiable Pairwise Risk-Ranking Loss and Optimizer. |
| [joint_risk/specialist_verifier.py](src/defense/joint_risk/specialist_verifier.py) | 64 | 2 + 0 | Optional Secondary Specialist Verifier (J16 extended architecture). |
| [pareto_optimizer.py](src/defense/pareto_optimizer.py) | 111 | 6 + 1 | Exact discrete Pareto prefix optimizer for class-conditional thresholds (Gap 3). |
| [pca_consistency.py](src/defense/pca_consistency.py) | 59 | 8 + 1 | Source-benign PCA reconstruction residual signal V_pca (Gap 2). |
| [residual_fusion.py](src/defense/residual_fusion.py) | 80 | 4 + 1 | Guarded logit-offset residual risk fusion (Gap 2). |
| [risk_fusion.py](src/defense/risk_fusion.py) | 114 | 7 + 3 | Risk fusion and source-validation calibration of (wu, wd, wv) and tau (Gap 2). |
| [selective_gate.py](src/defense/selective_gate.py) | 205 | 5 + 4 | False-alarm-aware selective prediction evaluation & risk-coverage curves (Gap 3). |
| [selective_policies.py](src/defense/selective_policies.py) | 55 | 10 + 0 | Constrained & class-conditional selective prediction policies (Gap 3 Phase 7). |
| [soft_consistency.py](src/defense/soft_consistency.py) | 44 | 5 + 0 | Continuous soft-consistency validity signal V_soft (Gap 2 Phase 6). |
| [uncertainty.py](src/defense/uncertainty.py) | 10 | 4 + 2 | Predictive uncertainty signal U(x) using normalized binary Shannon entropy. |

### `src/evaluation` (12 files)

| File | Lines | Used by (code + tests) | Purpose |
|---|---:|---:|---|
| [ablation.py](src/evaluation/ablation.py) | 151 | 4 + 1 | Component ablation runner A1-A7 across coverage levels (Gap 2 & Phase 9). |
| [cohort_evidence.py](src/evaluation/cohort_evidence.py) | 114 | 7 + 1 | Measurements bound to the actual harmonised source and target samples. |
| [evidence_validator.py](src/evaluation/evidence_validator.py) | 534 | 3 + 1 | Strict evidence validator for Gaps 4, 5, and 6 (Stage 8). |
| [hypothesis_checks.py](src/evaluation/hypothesis_checks.py) | 167 | 1 + 1 | Paired inference on run-level evidence. Missing comparisons remain explicit. |
| [latency_profiler.py](src/evaluation/latency_profiler.py) | 147 | 1 + 1 | Per-flow latency profiler for Gap 6 XAI strategy comparison. |
| [metrics.py](src/evaluation/metrics.py) | 73 | 6 + 1 | Classification and compute-cost metrics (Phase 6). |
| [plotting.py](src/evaluation/plotting.py) | 273 | 3 + 0 | Publication-grade figure generators (Phases 7, 9, 12, 13). |
| [remaining_gap_gate.py](src/evaluation/remaining_gap_gate.py) | 478 | 12 + 2 | Registered pass/fail gates for Gaps 2–5. |
| [remaining_replay.py](src/evaluation/remaining_replay.py) | 188 | 17 + 1 | Offline evaluation on the sealed and V3 six-feature forests. |
| [replay.py](src/evaluation/replay.py) | 110 | 3 + 0 | Replay sealed local model bundles without fitting or changing release files. |
| [statistical_tests.py](src/evaluation/statistical_tests.py) | 102 | 3 + 0 | Bootstrap CIs, paired Wilcoxon tests, Holm correction, and hypothesis table (Phase 9). |
| [statistical_validation.py](src/evaluation/statistical_validation.py) | 105 | 10 + 0 | Statistical validation utilities for V9 cross-domain evaluation. |

### `src/explainability` (8 files)

| File | Lines | Used by (code + tests) | Purpose |
|---|---:|---:|---|
| [cohort_builder.py](src/explainability/cohort_builder.py) | 35 | 3 + 1 | Deterministic cohort sampling and provenance for Gap 5 mixed-class evaluation. |
| [conditional_separation.py](src/explainability/conditional_separation.py) | 60 | 8 + 1 | Support-aware correctness separation estimates (overall and class-conditional). |
| [explanation_trigger.py](src/explainability/explanation_trigger.py) | 202 | 2 + 2 | Risk-triggered lightweight SHAP explanation strategy (Gap 6). |
| [normalized_fidelity.py](src/explainability/normalized_fidelity.py) | 33 | 6 + 1 | Original, normalized, signed, and random-control deletion fidelity metrics. |
| [reliability.py](src/explainability/reliability.py) | 136 | 10 + 3 | Four-dimensional SHAP reliability evaluation: Fidelity, Stability, Consistency, Robustness (Gap 5). |
| [shap_conditions.py](src/explainability/shap_conditions.py) | 88 | 4 + 1 | Four-condition SHAP evaluation registry with matched-pair tracking (Gap 5). |
| [shap_explainer.py](src/explainability/shap_explainer.py) | 129 | 2 + 2 | TreeSHAP wrapper with background hash, feature validation, and NaN guards (Gap 5). |
| [shap_pairing.py](src/explainability/shap_pairing.py) | 101 | 1 + 1 | Strict matched-pair validation for SHAP reliability comparisons (Gap 5). |

### `src/features` (2 files)

| File | Lines | Used by (code + tests) | Purpose |
|---|---:|---:|---|
| [harmonized_features.py](src/features/harmonized_features.py) | 99 | 4 + 0 | Harmonized F_COMMON_V2 feature contract across CIC-IDS2017, UNSW-NB15, and ToN-IoT. |
| [scale_free_features.py](src/features/scale_free_features.py) | 105 | 7 + 1 | F_HYBRID_SCALE_FREE_V1. Byte-derived features require separate approval. |

### `src/hybrid` (10 files)

| File | Lines | Used by (code + tests) | Purpose |
|---|---:|---:|---|
| [adaptation.py](src/hybrid/adaptation.py) | 278 | 2 + 1 | Unlabeled adaptation. Only the source wrapper receives attack labels. |
| [baseline.py](src/hybrid/baseline.py) | 91 | 1 + 0 | Matched refit of the original F6 random forest configuration. |
| [contrasts.py](src/hybrid/contrasts.py) | 175 | 1 + 0 | Summarize paired component comparisons without selecting on target results. |
| [data.py](src/hybrid/data.py) | 124 | 11 + 1 | Read pinned cohorts without opening label files during feature processing. |
| [downstream.py](src/hybrid/downstream.py) | 242 | 0 + 1 | Exploratory downstream diagnostics on frozen operating points. |
| [evaluation.py](src/hybrid/evaluation.py) | 453 | 2 + 1 | Hold-out evaluation and independent evidence checks for the hybrid grid. |
| [experiment.py](src/hybrid/experiment.py) | 189 | 1 + 0 | Stage one. Fit each source once per seed and each adaptation once per direction. |
| [models.py](src/hybrid/models.py) | 263 | 6 + 1 | Source-only screening, group cross-fitting, calibration and fusion. |
| [training.py](src/hybrid/training.py) | 143 | 1 + 1 | All optimization happens here, without target test data. |
| [verification.py](src/hybrid/verification.py) | 166 | 1 + 0 | Replay evidence against the pinned inputs and registered criteria. |

### `src/models` (7 files)

| File | Lines | Used by (code + tests) | Purpose |
|---|---:|---:|---|
| [baselines.py](src/models/baselines.py) | 54 | 1 + 0 | Scikit-learn baseline models (Phase 6). |
| [calibration.py](src/models/calibration.py) | 40 | 7 + 3 | Source-only probability calibration (Phase 6 & Gap 7). |
| [dl_models.py](src/models/dl_models.py) | 120 | 2 + 0 | PyTorch MLP baseline for tabular intrusion detection (Phase 6). |
| [ensemble.py](src/models/ensemble.py) | 166 | 0 + 1 | Stacking ensemble: RF + ExtraTrees + HistGradientBoosting with leakage-safe fitting. |
| [group_dro.py](src/models/group_dro.py) | 60 | 4 + 0 | GroupDRO subgroup-reweighted training wrapper (Phase 6). |
| [protocol_experts.py](src/models/protocol_experts.py) | 60 | 5 + 0 | Protocol-specific Mixture of Experts classifier (Phase 5). |
| [random_forest.py](src/models/random_forest.py) | 40 | 1 + 1 | Main Random Forest trainer and source-validation hyperparameter tuner (Phase 6). |

### `src/monitoring` (1 files)

| File | Lines | Used by (code + tests) | Purpose |
|---|---:|---:|---|
| [population_drift.py](src/monitoring/population_drift.py) | 67 | 1 + 1 | Population Stability Index (PSI) and Kolmogorov-Smirnov drift monitor. |

### `src/proposed` (2 files)

| File | Lines | Used by (code + tests) | Purpose |
|---|---:|---:|---|
| [flows.py](src/proposed/flows.py) | 206 | 8 + 1 | Separate uniform PCAP and exploratory CSV inputs for the Gap 1 classifiers. |
| [risk.py](src/proposed/risk.py) | 195 | 3 + 1 | Three-signal fusion and class-conditional selective prediction for frozen scores. |

### `src` (1 files)

| File | Lines | Used by (code + tests) | Purpose |
|---|---:|---:|---|
| [qacs.py](src/qacs.py) | 82 | 3 + 3 | Core QACS-IDS architecture combining calibrated model, risk engine, and selective gate (Phase 5). |

### `src/utils` (5 files)

| File | Lines | Used by (code + tests) | Purpose |
|---|---:|---:|---|
| [experiment_manifest.py](src/utils/experiment_manifest.py) | 230 | 6 + 2 | Experiment manifest: unique run IDs, status lifecycle, and output hash registry. |
| [io.py](src/utils/io.py) | 45 | 17 + 4 | Lightweight I/O helpers for configs, JSON reports, and directories. |
| [leakage.py](src/utils/leakage.py) | 127 | 21 + 6 | Programmatic enforcement of Gap 7 (leakage-free source-only calibration). |
| [run_evidence.py](src/utils/run_evidence.py) | 140 | 3 + 1 | Versioned run records. Shared CSVs and plots are rebuildable release views. |
| [seed.py](src/utils/seed.py) | 18 | 5 + 1 | Global deterministic seeding utilities. |

### `scripts` (94 files)

| File | Lines | Used by (code + tests) | Purpose |
|---|---:|---:|---|
| [audit_gap8_archives.py](scripts/audit_gap8_archives.py) | 135 | 0 + 0 | Phase 4: Gap 8 Remediation — Archive Integrity, Recovery Manifest & NetFlow v9 Schema Parity. |
| [audit_hybrid_features.py](scripts/audit_hybrid_features.py) | 4 | 0 + 0 | Short launcher for the hybrid pipeline. |
| [audit_original_archives.py](scripts/audit_original_archives.py) | 81 | 0 + 0 | Audit original dataset archives for PCAPs, CSVs, and verifiable F_COMMON_V2 columns. |
| [audit_research_evidence.py](scripts/audit_research_evidence.py) | 87 | 0 + 0 | Hash and classify saved research evidence. |
| [build_common_features.py](scripts/build_common_features.py) | 76 | 0 + 0 | Validate F_COMMON_V2 contract across CIC-IDS2017, UNSW-NB15, and ToN-IoT. |
| [build_output_notebook.py](scripts/build_output_notebook.py) | 203 | 0 + 0 | Build notebooks/OUTPUT.ipynb matching QACS_IDS_Colab_and_Jupyter.ipynb style. |
| [build_unified_deliverables.py](scripts/build_unified_deliverables.py) | 117 | 1 + 0 | Generate unified figures and notebooks/QACS_IDS_FINAL.ipynb from verified outputs. |
| [build_version_notebooks.py](scripts/build_version_notebooks.py) | 137 | 0 + 0 | Generate individual pre-rendered .ipynb notebooks for every results version. |
| [check_cohorts.py](scripts/check_cohorts.py) | 150 | 2 + 0 | Verify the six-direction classification release and independently replay its gates. |
| [check_outputs.py](scripts/check_outputs.py) | 199 | 0 + 0 | Strict evidence-artifact completeness checker for supported E1-E6 runs. |
| [csv_final_study.py](scripts/csv_final_study.py) | 153 | 0 + 0 | Frozen CSV transfer study. Execute once from project root with python -m scripts.csv_final_study. |
| [evaluate_proposed_gaps.py](scripts/evaluate_proposed_gaps.py) | 233 | 1 + 1 | Evaluate registered risk/selection criteria and the paired mixed SHAP extension. |
| [evaluate_proposed_local_shap.py](scripts/evaluate_proposed_local_shap.py) | 88 | 0 + 1 | Paired Gap 5 sensitivity analysis with local source donors. |
| [evaluate_remaining_gaps.py](scripts/evaluate_remaining_gaps.py) | 72 | 0 + 0 | Run the registered Gap 2–5 gates. |
| [extract_uniform_pcaps.py](scripts/extract_uniform_pcaps.py) | 174 | 1 + 1 | Phase 0 & 1: Read-only, disk-safe streaming NFStream extraction for all 5 CIC PCAPs + UNSW 1.pcap. |
| [fix_gap1_advanced.py](scripts/fix_gap1_advanced.py) | 272 | 2 + 0 | Advanced Gap 1 pipeline under strict Protocol S (source-only) and Protocol U (unlabeled adaptation). |
| [fix_gap1_lodo.py](scripts/fix_gap1_lodo.py) | 131 | 0 + 0 | Fresh Gap 1 Leave-One-Domain-Out (LODO) & log1p experiment (3 original datasets). |
| [fix_gap5_500_pairs.py](scripts/fix_gap5_500_pairs.py) | 181 | 0 + 0 | Fresh Gap 5 experiment: expand valid_adversarial to 500 unique pairs/run (9,000 total). |
| [freeze_e1_baseline.py](scripts/freeze_e1_baseline.py) | 317 | 0 + 0 | Freeze the current E1 model and create target-side diagnostics without extraction. |
| [improve_gap2_dvpca.py](scripts/improve_gap2_dvpca.py) | 117 | 0 + 0 | Gap 2 Improvement: Rank-1/2 V_pca + Source-Weighted D + V_pca Fusion (no noisy U). |
| [inventory_project.py](scripts/inventory_project.py) | 86 | 1 + 0 | Generate unified project, dataset, and historical evidence registries. |
| [make_tables.py](scripts/make_tables.py) | 204 | 0 + 1 | Aggregate results, compute statistical tests & CIs, plots, and hypothesis outcomes (Phase 9). |
| [prepare_proposed_replay.py](scripts/prepare_proposed_replay.py) | 151 | 0 + 0 | Build only the frozen inputs required by Gaps 2, 3 and 5. |
| [remediate_gap1_and_finalize.py](scripts/remediate_gap1_and_finalize.py) | 148 | 0 + 0 | Phase 5: Gap 1 Three-Tier Evaluation (CSV_HARMONIZED_SCOPE + Track B v3) & FINAL_GAP_COMPLETION_MATRIX_V2. |
| [remediate_gap2_fusion.py](scripts/remediate_gap2_fusion.py) | 305 | 0 + 1 | Phase 1: Gap 2 Remediation — OOF Platt/Isotonic Calibration + Simplex Convex Fusion. |
| [remediate_gap3_selective.py](scripts/remediate_gap3_selective.py) | 209 | 0 + 1 | Phase 2: Gap 3 Remediation — Oracle Separation, Clopper-Pearson/Wilson CIs, NP Umbrella & LTT. |
| [remediate_gap5_shap.py](scripts/remediate_gap5_shap.py) | 123 | 0 + 0 | Audit frozen mixed cohorts. sklearn RF raw output already represents probability. |
| [replay_explanations.py](scripts/replay_explanations.py) | 162 | 1 + 0 | Measure SHAP reliability and per-flow latency for sealed E1-E6 runs. |
| [report_proposed_gaps.py](scripts/report_proposed_gaps.py) | 167 | 0 + 0 | Independently verify the Gap 1 CSV experiment and summarize unresolved gaps. |
| [run_all.py](scripts/run_all.py) | 355 | 0 + 0 | Run reproducible source-to-target experiments with pair-specific feature spaces. |
| [run_classifier_feasibility.py](scripts/run_classifier_feasibility.py) | 141 | 0 + 0 | Fresh F_COMMON_V2 classifier feasibility test across E1-E6 (3 original datasets). |
| [run_combined_hybrid.py](scripts/run_combined_hybrid.py) | 4 | 0 + 0 | Short launcher for the hybrid pipeline. |
| [run_complete_pipeline.py](scripts/run_complete_pipeline.py) | 153 | 0 + 0 | Unified QACS-IDS pipeline orchestrator. |
| [run_csv_gaps_completion.py](scripts/run_csv_gaps_completion.py) | 218 | 0 + 0 | Execute Steps 1-6 (zero-PCAP CSV completion) for Gaps 7, 4, 6, 5 and update v9 gate summary. |
| [run_e1_class_weight_ablation.py](scripts/run_e1_class_weight_ablation.py) | 362 | 0 + 1 | Compare CIC Random Forest class weights before one frozen UNSW evaluation. |
| [run_emergency_experiments.py](scripts/run_emergency_experiments.py) | 218 | 0 + 0 | Emergency 30-minute unified scientific experiments across all 18 frozen runs. |
| [run_final_gap_resolution_v9.py](scripts/run_final_gap_resolution_v9.py) | 253 | 0 + 0 | Run QACS-IDS v9 from repository root. No downloads or repository operations. |
| [run_final_resolution.py](scripts/run_final_resolution.py) | 84 | 0 + 0 | Unified Final Resolution Orchestrator (Steps 11-14). |
| [run_gap1_final.py](scripts/run_gap1_final.py) | 29 | 1 + 0 | Gap 1: Cross-benchmark generalisation consolidation (E1-E6, seeds 11/22/42). |
| [run_gap1_v11.py](scripts/run_gap1_v11.py) | 270 | 0 + 0 | Gap 1 V11 — Efficient Cross-Domain Generalization Pipeline. |
| [run_gap2_final.py](scripts/run_gap2_final.py) | 32 | 1 + 0 | Gap 2: Multi-signal risk fusion consolidation (V_soft + A1-A12 ablation). |
| [run_gap2_pca_residual.py](scripts/run_gap2_pca_residual.py) | 246 | 0 + 0 | Gap 2: Benign PCA residual (V_pca) + Guarded Residual Risk Fusion across 18 bundles. |
| [run_gap2_v2_cdf.py](scripts/run_gap2_v2_cdf.py) | 155 | 0 + 0 | Part A: Gap 2 F_COMMON_V2 (14 features) V_pca + Source-CDF D Fusion across 18 runs. |
| [run_gap3_conformal_pareto.py](scripts/run_gap3_conformal_pareto.py) | 213 | 0 + 0 | Gap 3: Split Conformal + Exact Discrete Pareto Selective Prediction across 18 bundles. |
| [run_gap3_final.py](scripts/run_gap3_final.py) | 28 | 1 + 0 | Gap 3: Selective prediction consolidation (class-conditional & constrained). |
| [run_gap4_final.py](scripts/run_gap4_final.py) | 28 | 1 + 0 | Gap 4: Robustness validation preservation (mild noise + paired CI). |
| [run_gap5_calibrated_fidelity.py](scripts/run_gap5_calibrated_fidelity.py) | 99 | 0 + 0 | Part B: Gap 5 Calibrated Deletion Fidelity & Class-Conditional Separation across 18 runs. |
| [run_gap5_final.py](scripts/run_gap5_final.py) | 31 | 1 + 0 | Gap 5: SHAP stability & path-dependent additivity consolidation. |
| [run_gap5_mixed_fidelity.py](scripts/run_gap5_mixed_fidelity.py) | 192 | 0 + 0 | Gap 5 mixed-class cohorts + normalized class-conditional fidelity runner. |
| [run_gap6_final.py](scripts/run_gap6_final.py) | 24 | 1 + 0 | Gap 6: Risk-triggered explainability efficiency consolidation. |
| [run_gap7_final.py](scripts/run_gap7_final.py) | 31 | 1 + 0 | Gap 7: Data leakage prevention audit verification. |
| [run_gap8_final.py](scripts/run_gap8_final.py) | 36 | 1 + 0 | Gap 8: Feature compatibility verification for the 3 original datasets. |
| [run_gap_evidence.py](scripts/run_gap_evidence.py) | 1352 | 2 + 3 | Evidence runner for Gaps 2-7 across E1-E6 and frozen seeds. |
| [run_hybrid_ablations.py](scripts/run_hybrid_ablations.py) | 4 | 0 + 0 | Short launcher for the hybrid pipeline. |
| [run_hybrid_feasibility.py](scripts/run_hybrid_feasibility.py) | 4 | 0 + 0 | Short launcher for the hybrid pipeline. |
| [run_hybrid_gap2.py](scripts/run_hybrid_gap2.py) | 4 | 0 + 0 | Short launcher for the hybrid pipeline. |
| [run_hybrid_gap3.py](scripts/run_hybrid_gap3.py) | 4 | 0 + 0 | Short launcher for the hybrid pipeline. |
| [run_hybrid_gap4.py](scripts/run_hybrid_gap4.py) | 4 | 0 + 0 | Short launcher for the hybrid pipeline. |
| [run_hybrid_gap5.py](scripts/run_hybrid_gap5.py) | 4 | 0 + 0 | Short launcher for the hybrid pipeline. |
| [run_hybrid_gap6.py](scripts/run_hybrid_gap6.py) | 4 | 0 + 0 | Short launcher for the hybrid pipeline. |
| [run_hybrid_pipeline.py](scripts/run_hybrid_pipeline.py) | 105 | 0 + 0 | QACS hybrid CLI. Each new fit writes a separate evidence directory. |
| [run_joint_gap23.py](scripts/run_joint_gap23.py) | 206 | 0 + 0 | Master orchestrator for JCRS (Joint Class-Conditional Risk Learning & Safety-Constrained Selective Prediction). |
| [run_pair.py](scripts/run_pair.py) | 1766 | 9 + 3 | Single-source / source-target experiment runner (Phases 6-10). |
| [run_phase2_baselines.py](scripts/run_phase2_baselines.py) | 658 | 0 + 1 | Reproduce the two CIC-IDS2017/UNSW-NB15 baseline transfer directions. |
| [run_phase2_error_analysis.py](scripts/run_phase2_error_analysis.py) | 2631 | 0 + 0 | Analyze saved Phase 2 predictions without retraining or changing thresholds. |
| [run_phase3_initial_models.py](scripts/run_phase3_initial_models.py) | 1091 | 3 + 1 | Train the first Phase 3 class-weight candidates on the frozen E1/E2 setup. |
| [run_phase3_stability.py](scripts/run_phase3_stability.py) | 1316 | 1 + 1 | Run source-only multi-seed Phase 3 Random Forest stability experiments. |
| [run_phase3_tree_comparison.py](scripts/run_phase3_tree_comparison.py) | 1155 | 0 + 1 | Compare Extra Trees and HistGradientBoosting with frozen Phase 3 Random Forests. |
| [run_proposed_gap1.py](scripts/run_proposed_gap1.py) | 182 | 2 + 1 | Source-only comparison for the proposed four classifiers. No downstream fitting. |
| [run_protocol_experts_groupdro.py](scripts/run_protocol_experts_groupdro.py) | 116 | 0 + 0 | Run Phases 5-7: Protocol Experts + GroupDRO on F_COMMON_V3C across 18 runs. |
| [run_replacement_classifier.py](scripts/run_replacement_classifier.py) | 871 | 0 + 1 | Source-only replacement-classifier comparison for the six E1-E6 directions. |
| [run_s_hybrid.py](scripts/run_s_hybrid.py) | 4 | 0 + 0 | Short launcher for the hybrid pipeline. |
| [run_track_b_v3_pipeline.py](scripts/run_track_b_v3_pipeline.py) | 419 | 1 + 1 | Track B NetFlow v3 Unified Pipeline (Phases 0-4: Gaps 1, 2, 3, 4, 5, 6, 7, 8). |
| [run_u_hybrid.py](scripts/run_u_hybrid.py) | 4 | 0 + 0 | Short launcher for the hybrid pipeline. |
| [run_unified_improvements.py](scripts/run_unified_improvements.py) | 115 | 0 + 0 | Run V_soft (Gap 2) and class-conditional selective prediction (Gap 3) across E1-E6. |
| [run_uniform_cic_crossday.py](scripts/run_uniform_cic_crossday.py) | 259 | 0 + 0 | Phases 2-6: Uniform NFStream F_UNIFORM_V1 Cross-Day Validation (CIC-IDS2017 Monday-Friday). |
| [run_uniform_inventory.py](scripts/run_uniform_inventory.py) | 40 | 0 + 0 | Phase 0A: Read-only Uniform Resolution inventory & Gate A check. |
| [run_v10_complete_evaluation.py](scripts/run_v10_complete_evaluation.py) | 275 | 1 + 0 | Config-driven V10 evaluation orchestrator (zero hardcoded statuses). |
| [run_v9_complete_evaluation.py](scripts/run_v9_complete_evaluation.py) | 295 | 0 + 0 | Integrated V9 evaluation orchestrator (Track A baseline audit & stats). |
| [smoke_test.py](scripts/smoke_test.py) | 64 | 0 + 0 | Quick synthetic end-to-end smoke test (single E1 pair). |
| [v9_archive_check.py](scripts/v9_archive_check.py) | 73 | 1 + 0 | Recheck archived releases in scratch with their original notebook exports. |
| [v9_development.py](scripts/v9_development.py) | 231 | 5 + 1 | CIC-only diagnostic. Friday is a historical development cohort. |
| [v9_evidence.py](scripts/v9_evidence.py) | 241 | 2 + 0 | Separate the frozen CSV gates, the foundation prediction cache and CIC development. |
| [v9_integrity.py](scripts/v9_integrity.py) | 128 | 11 + 1 | Read-only local ZIP record inspection. Never trust unverified payloads. |
| [v9_mapping.py](scripts/v9_mapping.py) | 163 | 3 + 0 | Independent replay using sorted endpoint pairs and grouped annotation ranges. |
| [v9_recover.py](scripts/v9_recover.py) | 100 | 1 + 1 | Stream verified stored PCAPs to isolated temporary files for NFStream. |
| [v9_regression.py](scripts/v9_regression.py) | 158 | 2 + 0 | Post hoc checks on frozen Friday development scores. No target model selection. |
| [v9_replay.py](scripts/v9_replay.py) | 264 | 1 + 1 | Retrospective audit from saved row predictions, and a source-only ranking trial. |
| [v9_report.py](scripts/v9_report.py) | 546 | 1 + 0 | Generate scoped reports from v9 checkpoints. Preserve pre-v9 notebook cells. |
| [v9_source.py](scripts/v9_source.py) | 159 | 1 + 0 | Source development only. Leave one attack-bearing CIC training day out. |
| [v9_unsw.py](scripts/v9_unsw.py) | 134 | 1 + 0 | Conservative UNSW development alignment with released labelled flow tables. |
| [v9_unsw_development.py](scripts/v9_unsw_development.py) | 334 | 2 + 1 | Chronological development study on locally recovered UNSW captures only. |
| [v9_unsw_regression.py](scripts/v9_unsw_regression.py) | 197 | 1 + 1 | Paired checks on the frozen UNSW development classifier at its source thresholds. |
| [verify_hybrid_evidence.py](scripts/verify_hybrid_evidence.py) | 4 | 0 + 0 | Short launcher for the hybrid pipeline. |

### `tests` (33 files)

| File | Lines | Tests | Purpose |
|---|---:|---:|---|
| [hybrid/test_hybrid.py](tests/hybrid/test_hybrid.py) | 136 | 8 | Tests for hybrid. |
| [test_attack_accounting.py](tests/test_attack_accounting.py) | 208 | 9 | Tests for attack accounting correctness (Gap 4). |
| [test_attacks_and_xai.py](tests/test_attacks_and_xai.py) | 84 | 5 | Unit tests for Gaps 4 & 5 and drift monitoring. |
| [test_audit_fixes.py](tests/test_audit_fixes.py) | 121 | 8 | Regression tests for audit fixes (Phases 1, 5, 7). |
| [test_class_weight_ablation.py](tests/test_class_weight_ablation.py) | 14 | 1 | Tests for class weight ablation. |
| [test_cohort_evidence.py](tests/test_cohort_evidence.py) | 222 | 15 | Regression tests for paired evidence and failure handling, using isolated fixtures. |
| [test_conformal_pareto.py](tests/test_conformal_pareto.py) | 38 | 2 | Unit tests for SplitConformalSelector and exact_pareto_search (Gap 3). |
| [test_directional_scope.py](tests/test_directional_scope.py) | 56 | 2 | Tests for directional scope. |
| [test_evidence_validator.py](tests/test_evidence_validator.py) | 52 | 1 | Tests for evidence validator. |
| [test_final_gap_resolution_v9.py](tests/test_final_gap_resolution_v9.py) | 150 | 9 | Tests for final gap resolution v9. |
| [test_final_gate.py](tests/test_final_gate.py) | 80 | 6 | Phase 14 automated validation gate. |
| [test_gap6_gap7_contracts.py](tests/test_gap6_gap7_contracts.py) | 260 | 9 | Read-only policy tests. All generated evidence uses pytest's temporary workspace. |
| [test_gap_evidence.py](tests/test_gap_evidence.py) | 515 | 32 | Gap 2-7 focused evidence tests. |
| [test_ingestion.py](tests/test_ingestion.py) | 181 | 8 | Tests for ingestion. |
| [test_joint_gap23.py](tests/test_joint_gap23.py) | 100 | 5 | Unit and integration tests for JCRS (Joint Gap 2 & Gap 3). |
| [test_latency_percentiles.py](tests/test_latency_percentiles.py) | 151 | 9 | Tests for per-flow latency percentile computation (Gap 6). |
| [test_leakage_and_mapping.py](tests/test_leakage_and_mapping.py) | 274 | 16 | Unit tests for Phase 4 & 8: Leakage controls (Gap 7) and semantic feature mapping (Gap 8). |
| [test_mixed_fidelity.py](tests/test_mixed_fidelity.py) | 48 | 4 | Unit tests for Gap 5 mixed-class cohorts, normalized fidelity, and conditional separation. |
| [test_pca_residual.py](tests/test_pca_residual.py) | 50 | 3 | Unit tests for BenignPCAConsistency and GuardedResidualFusion (Gap 2). |
| [test_phase2_baselines.py](tests/test_phase2_baselines.py) | 40 | 2 | Tests for phase2 baselines. |
| [test_phase3_initial_models.py](tests/test_phase3_initial_models.py) | 77 | 4 | Tests for phase3 initial models. |
| [test_phase3_stability.py](tests/test_phase3_stability.py) | 93 | 3 | Tests for phase3 stability. |
| [test_phase3_tree_comparison.py](tests/test_phase3_tree_comparison.py) | 257 | 6 | Tests for phase3 tree comparison. |
| [test_proposed_gaps.py](tests/test_proposed_gaps.py) | 195 | 10 | Tests for proposed gaps. |
| [test_qacs_and_defense.py](tests/test_qacs_and_defense.py) | 156 | 10 | Unit tests for Phases 5, 6, 7 (Gaps 2 & 3): QACSIDS smoke, risk signals, and repeatability. |
| [test_query_budget.py](tests/test_query_budget.py) | 90 | 10 | Tests for strict query-budget enforcement (Gap 4). |
| [test_remaining_gap_gate.py](tests/test_remaining_gap_gate.py) | 178 | 6 | Tests for remaining gap gate. |
| [test_remaining_gaps.py](tests/test_remaining_gaps.py) | 95 | 8 | Tests for remaining gaps. |
| [test_remediated_gaps_v2.py](tests/test_remediated_gaps_v2.py) | 126 | 12 | Unit and non-regression tests for remediated_gaps_v2 (Phases 0-5). |
| [test_replacement_classifier.py](tests/test_replacement_classifier.py) | 52 | 2 | Tests for replacement classifier. |
| [test_shap_conditions.py](tests/test_shap_conditions.py) | 180 | 13 | Tests for SHAP condition registry and matched-pair validation (Gap 5). |
| [test_track_b_v3.py](tests/test_track_b_v3.py) | 42 | 2 | Tests for Track B NetFlow v3 discovery, schema, and group-disjoint splits. |
| [test_uniform_pipeline.py](tests/test_uniform_pipeline.py) | 33 | 2 | Tests for Phase 0-6 Uniform NFStream PCAP discovery, canonical 5-tuple mapping, and outputs. |

## Appendix B. Other files

| Location | Contents | Comment |
|---|---|---|
| `configs/` | Dataset, feature, constraint, model and gate settings | `remaining_gaps.yaml` holds the official targets for Gaps 2–5 |
| `docs/` | Hypotheses, decisions, plans, phase 2–3 reports, paper outline | `gap_matrix.csv` is out of date |
| `Data_sets/` | 85 GB of archives and captures | Two archives are cut off (Gap 8) |
| `models/` | 9 saved model folders | Older E1, E3 and single-source models |
| `experiments/` | E1 baseline, FE2 and CW trials | Historical |
| `notebooks/` | 5 main and 14 version notebooks | The Colab notebook has one saved error |
| `AUDIT_20261213/` | Earlier file-by-file audit | Snapshot from 13 December |
| `CSV_DATASET_AND_VARIABLE_ANALYSIS.md` | 7.5 MB variable listing | Too large to read comfortably; use the guide in `docs/` |

### Result folders

| Folder under `results/` | Contents |
|---|---|
| `final_gap_resolution_v9` | Latest full review, main evidence |
| `tables/remediated_gaps_v2` | Latest Gap 1, 2, 3, 5 and 8 attempts |
| `tables/remaining_gaps`, `proposed_gaps`, `hybrid_gaps` | Gate inputs and frozen predictions |
| `uniform_resolution` | CIC PCAP features and labels |
| `track_b_v3` | Separate NetFlow v3 study |
| `joint_gap23_v1` | Joint Gap 2 and 3 trial |
| `foundation`, `runs` | Checked cohorts and sealed runs |
| `v2` to `v10`, `advanced_v7`, `hybrid_v1`, `unified`, `final_resolution`, `root_cause_fix`, `replacement_classifier` | Earlier versions, keep as history |
| `_archive_100tree`, `phase2`, `phase3`, `phase4` | Oldest experiments, about 3.2 GB |
| `gap1_v11_optimized` | Unfinished, screening only |
| `csv_final_study`, `checkpoints`, `processed` | Empty |

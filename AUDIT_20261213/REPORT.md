# QACS-IDS technical and scientific audit

**13 December 2026 · Working tree at 82d54c1 · Read-only review of the original project**

## 1. What the team can claim

QACS-IDS reads a network flow, predicts whether it represents an attack, and decides whether to accept its own decision or refer it for inspection. It also studies when to explain a prediction. The best-supported finding is **poor transfer between datasets**, especially when training on UNSW and testing on CIC. Six saved prediction files reproduce the headline classification metrics. A passing output checker alone does not establish that the proposed system reliably detects attacks.

| Direction | Seeds | Mean accuracy | Mean macro F1 | Mean attack recall | Mean false-positive rate | Mean coverage in main table |
|---|---|---|---|---|---|---|
| E1 · CIC → UNSW | 11, 22, 42 | 51.79% | 0.44883 | 15.16% | 3.33% | 55.26% |
| E3 · UNSW → CIC | 11, 22, 42 | 75.84% | 0.43406 | 0.35% | 5.63% | 22.87% |

These are unweighted averages over the three saved seeds. Coverage is reported from the main table. Raw acceptance masks are missing from the six primary prediction files. E3 coverage conflicts with a separate comparison table. No deployment or superiority claim is justified from these numbers.

**Read one case first.** In E3 seed 11, 39,423 rows were attacks. The model found 75 and missed 39,348. It flagged 7,525 benign flows. Accuracy was 76.56% because most rows were benign. Calling every row benign would score 80.29% accuracy on this cohort and detect zero attacks. This illustrates why recall and the false-alarm burden must accompany accuracy.

**Release decision.** Use the six primary classification rows as descriptive evidence, with limitations and dataset roles stated. Keep G2–G3 comparative results, G4 exact replay, G5 attribution-trace claims, H1–H7 decisions and real-data G8 compatibility claims provisional. The cost study supports a measured reduction in average explanation work on its saved sample. It does not establish a unique advantage over the event policy or preservation of explanation quality.

### How to use this package

Start with [the coverage summary](summary.csv), [all files](files.csv), [function and class index](functions.csv), [result register](results.csv), [research map](gaps.csv) or [findings](issues.csv). Open the offline HTML edition to search across those tables and inspect the charts. A file row describes its purpose and limits. Join it to the other tables by relative path. The indexes distinguish measured properties, intended roles and inferred producers. A matching name or number is weaker evidence than an exact digest linked to a particular run.

## 2. Scope and evidence boundaries

| Category | Count | Verified | Incomplete or limited | Problems or qualifications | Remaining work |
| --- | --- | --- | --- | --- | --- |
| Project files excluding Git | 1440 | 1063 full content scans | 377 scoped reviews | 357 nonroutine work-plan entries | Keep snapshot and separate generated records |
| Git-tracked files | 1331 | 1054 full scans | 277 scoped reviews | See coverage for limits | Preserve commit and local differences |
| Project folders below root | 216 | 216 indexed | 0 missed in snapshot | 14 empty | Identify intentionally empty and unfinished output paths |
| Python files | 83 | 83 parsed, 78 full static reviews | 5 focused reviews | 27 nonroutine file entries, 12 lint diagnostics | Inspect code and functions indexes |
| Python definitions | 552 | 552 syntax and symbol records | 25 in five scope-limited files | 37 records with review notes | Test dynamic dispatch and unexercised paths |
| Dataset-side files | 5 | 3 full content checks | UNSW selected members and one changing temporary file | ToN missing separately, alternative CIC contains blank records | Validate other UNSW payloads only if required |
| Direct fitting or backward-call modules | 17 | 17 indexed, 15 full scans | 2 focused | 7 nonroutine entries | See training.csv, includes transformer and neighbour fits |
| Test modules excluding package marker | 17 | 17 parsed | 2 modules with recorded failures | 4 nonroutine entries including lint | Capture full traceback and skip reasons with permission |
| Research gaps | 8 | 8 mapped to code and evidence | 8 with unresolved scope or scientific conditions | 0 accepted as unconditional closure | See gaps.csv |
| Planned transfer directions | 6 | 2 with prediction-verified metrics | 4 blocked | 0 fully confirmed generalization claims | Resolve ToN and within-domain evidence |
| Primary direction and seed combinations | 6 | 6 classification checks | 3 conflicting selective comparisons | 3 E3 mismatches | Bind rows to immutable identities |
| Result tree including experiments and models | 1222 | 952 full scans | 270 binary or render reviews | 316 nonroutine work-plan entries | Check result and digest indexes |
| Stored evaluation checkpoints | 108 | 72 current checks plus 36 historical inspections | 36 historical excluded from current comparison | 14385 inconsistent current modified records | Reconcile exact evaluated inputs |
| Test cases in initial run | 155 | 152 passed | 2 failed and 1 skipped | 2 failures | No second run |
| Narrative files including exports and notebook | 21 | 17 Markdown text scans | 4 notebook or HTML inspections | 5 nonroutine entries | Reconcile outdated descriptions |
| Hidden pytest and compiled caches | 104 | 6 pytest content scans | 98 compiled headers only | Not research evidence | Keep separate from release |
| Git administration files | 2983 | 2983 paths and sizes | 2983 excluded from content | Git internals outside project analysis | Use git_inventory.csv for paths |

Counts overlap by design. The initial snapshot had 1,331 tracked files, 104 generated cache files and five dataset-side files. The result register is the union of 1,112 under `results/`, 56 under `experiments/` and 54 under `models/`. Of the 83 Python files, 51 are under `src/`, 14 under `scripts/` and 18 under `tests/` including its package marker. There are 398 functions with simple names, 115 dotted method or nested definitions, and 39 classes. A separate notebook function brings the index to 553 rows. Dotted names can also denote a local definition within a function.

**Coverage has a specific meaning.** A full content scan means the file was read end to end with the relevant parser, syntax tree, text scan or archive reader. It does not certify every branch, chart, formula or scientific statement. Source analysis combines static extraction and a focused review of high-impact execution paths. It is not a manual line-by-line proof of every routine. Partial reviews include 238 serialized objects, 98 compiled caches, 30 images, five source files scoped to defensive evaluation, three HTML files, one notebook, one large ZIP and one temporary download. No initial path was wholly inaccessible. Git internals have their own path and size inventory and were excluded from content analysis. No in-tree virtual environment or vendored dependency tree was found. The new audit directory is outside the initial snapshot.

The same workspace was changing during inspection. The original `Data_sets/Unconfirmed 291540.crdownload` disappeared and a separate temporary name was observed later. See [snapshot changes](changes.csv). A partial browser file does not establish a dataset's identity or completion. The configured ToN file was missing during the dataset check. Three local edits already existed in `results/dataset_audit/archive_integrity.csv`, its JSON counterpart and `results/reports/dataset_manifest.json`. The audit wrote no changes to the pre-existing project files.

The initial test invocation started before the detailed restriction arrived. It used `python -B -m pytest -q -p no:cacheprovider --tb=short`. Tests include fitting small fixtures. Also, `scripts/smoke_test.py` is discoverable and fits a synthetic forest at import. No further training, experiment restart, unpickling, notebook execution or project writer was used for this audit. A subsequent read-only `python -B scripts/check_outputs.py` passed. The output checker and pytest test different properties.

The test failures were `tests/test_audit_fixes.py::test_ensemble_predict_returns_int_dtype` at line 90, in a forest fit, and `tests/test_phase3_tree_comparison.py::test_candidate_fit_uses_source_partitions_and_saves_audit[HistGradientBoosting]`. The retained output did not identify the exact skipped case or conclusively establish either root cause. The cached last-failed file is historical. It should not override the observed test output. There are 142 top-level test functions, with parameterization affecting the collected case count. The [environment](environment.csv) contains all 16 declared active packages at or above minimum versions, on Python 3.11.9. Minimum versions do not freeze an environment. [Pyflakes](lint.csv) found 12 diagnostics including unused imports, unused assignments and a redundant formatted string.

## 3. Execution architecture

There is no single application startup file. The Makefile exposes commands. The main evidence workflow is `scripts/run_gap_evidence.py`. The general runner `scripts/run_all.py`, standalone `scripts/run_pair.py`, historical phase runners and notebook are separate entry points. Their output paths overlap. Treat them as separate experiments until the recorded inputs and model identities agree.

### Flow A · The four-way evidence path

```text
configs/*.yaml + validated archive metadata
    ↓ scripts/run_gap_evidence.py main → run_one
resolve_common_features → select the source archive members
    ↓ load_dataset → harmonise → make_labels → hash duplicate groups
build_source_four_way
    ├─ train 60% → fit the frozen transform, forest and domain reference
    ├─ calibration 10% → learn the probability correction
    ├─ selection 10% → choose classification, risk and explanation cutoffs
    └─ final validation 20% → measure the frozen source policy
    ↓ save_bundle + source_predictions.csv + running manifest
load target → apply_target → QACSIDS.signals → risk → decide
    ├─ classification and category reports
    ├─ risk ablations and accepted-error comparisons
    ├─ controlled robustness accounting → checkpoint verification
    └─ attribution comparisons and explanation timing
    ↓ merge stage outputs, save reports and figures
make_tables.py → statistical reports → check_outputs.py → reader notebook
```

The last reporting and checking commands are separate invocations. Feature eligibility is chosen **before** loading, harmonization precedes fitted preprocessing, and risk policy selection precedes target evaluation. The proposed sequential order would obscure these controls. The percentages are requested source fractions. Group isolation causes the realized fractions to vary.

### Flow B · Legacy runs, phase studies and evidence reuse

```text
Makefile → run_all.main → registry of directions → run_pair.load_harmonised_data
    ↓ prepare_source_system → optional source holdout → build_source
    ↓ baseline or tuned RF → calibration and cutoff share validation
    └─ evaluate_target_pair → shared model, table and report locations

run_phase2_baselines → saved predictions → run_phase2_error_analysis
    ↓ reference outcomes and diagnostics
run_phase3_initial_models → candidate comparisons
run_phase3_stability → split identities → run_phase3_tree_comparison
    ↓ source selection → only selected exploratory target comparisons
results/phase4 → dry-run partitions only, producing script unresolved

freeze_e1_baseline → E1_baseline_v2 → FE2 and class-weight comparisons
    ↓ frozen checksums                 ↓ validation and test diagnostics
notebooks/QACS_IDS_Colab_and_Jupyter.ipynb → reads previously saved artifacts
```

The historical studies inform each other. They do not run automatically in that order. Phase 2 and Phase 3 use **E2 for UNSW → CIC**, which corresponds to **E3** in the current registry. Modern E2 instead means CIC → ToN. Joining these on the experiment label alone produces an invalid comparison.

### Flow C · Why an observation is inspected

```text
harmonised row → frozen transformation → forest → calibrated probability p
       │                  │                             ├─ p ≥ classification threshold → label
       │                  │                             └─ entropy U
       │                  └─ source distance D
       └─ applicable validation rules → fraction V and hard-invalid flag
                          ↓
                 R = wu U + wd D + wv V
                          ↓
       no hard failure and R ≤ tau ? → accept label  |  otherwise inspect
                          ↓
              explain when R > tau_e or sent for inspection
```

The timing study uses a narrower risk-only mask. Its event policy uses inspection. These happen to select exactly the same rows in the saved timing files. That observation does not make the policies universally equivalent.

### Stage-by-stage references

| Stage | Purpose | Implementation and lines | Inputs | Logic | Outputs | Gaps |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Planning and scope | configs/experiment_config.yaml, scripts/run_gap_evidence.py main 645 | experiments, seeds and requested gaps | Only supported pairs and frozen seeds enter this runner | run plan | 1–8 |
| 2 | Archive preflight | src/data/validation_cli.py main 14, src/data/ingestion.py audit_archive 127, scripts/run_gap_evidence.py _recorded_archives 139 | dataset_config.yaml, ZIPs and audit table | Check members and status. Historical archive checks have different depth. | dataset inventory and metadata | 7,8 |
| 3 | Column eligibility | src/data/feature_mapping.py resolve_common_features 36 and harmonised_feature_columns 48 | mapping YAML, source and target names | Intersect semantic status before loading. Source UNSW uses training and target UNSW testing. | ordered feature plan | 8 |
| 4 | Read and harmonize | scripts/run_gap_evidence.py _load_cached_dataset 101, scripts/run_pair.py load_harmonised_data 237, src/data/ingestion.py load_dataset 311, src/data/feature_mapping.py harmonise 91 and make_labels 171 | matched streams, row cap and seed 11 | Parse chunks, sample, scale units and derive features. Hash equal feature rows for grouping. | raw harmonised frame, labels and categories | 1,7,8 |
| 5 | Split and transform | src/data/preprocessing.py source_splits 62, build_source_four_way 169, split_manifest 289 and src/utils/leakage.py FrozenPipeline 95 | source rows and duplicate groups | Try grouped splits. Train-only fit of imputation and scaling. Freeze for other roles. | train, calibration, selection, final validation, NPY and JSON | 7 |
| 6 | Learn and calibrate | scripts/run_gap_evidence.py run_one 340–373, src/models/calibration.py ProbCalibrator.fit, scripts/run_pair.py select_source_threshold 87 | source training, calibration and selection roles | Fit RF, calibrate score, maximize selection objective under false-positive cap, check final validation. | forest, calibrator, threshold and source probabilities | 1,7 |
| 7 | Choose review and explanation policy | src/defense/domain_score.py fit, constraints.py score, uncertainty.py uncertainty, risk_fusion.py calibrate_weights_and_tau 38, src/explainability/explanation_trigger.py choose_tau_e 14 | training reference, selection scores and labels | Calibrate weights and cutoffs before target scoring. Check held-out source risk. | QACSConfig and source final validation | 2,3,6 |
| 8 | Freeze and identify | src/qacs.py save_bundle, scripts/run_gap_evidence.py 468–567, src/utils/experiment_manifest.py create_manifest 62 | trained objects, split manifest and metadata | Save model and source outputs, register running manifest. | results/runs/gap_evidence and results/manifests | 4–7 |
| 9 | Target prediction | scripts/run_gap_evidence.py 569–594, scripts/run_pair.py evaluate_target_pair 642, src/data/preprocessing.py apply_target 325, src/qacs.py QACSIDS.decide | target member, frozen source transform and system | Return detector label and accept, inspect and explain decisions. | predictions and decision vectors | 1–3,6 |
| 10 | Measure and compare | src/evaluation/metrics.py classification_metrics 20, src/evaluation/ablation.py run_ablations 19, src/defense/selective_gate.py compare_selective_methods 71 | target truth, decision vectors and source reference | Calculate threshold metrics, ablations, risk and workload. | main, selective, ablation and category reports | 1–3 |
| 11 | Offline consistency and provenance | src/attacks/attack_checkpoint.py save_checkpoint 51, scripts/run_pair.py evaluate_target_pair | controlled study records and hashes | Record and verify accounting before accepting checkpoint evidence. | checkpoint JSON and robustness summaries | 4 |
| 12 | Explain and profile | src/explainability/shap_explainer.py RFShap.phi, reliability.py stability 39, explanation_trigger.py compare_strategies 50, src/evaluation/latency_profiler.py time_inference 89 | source background, matched examples and sampled rows | Calculate contribution comparisons and timing distributions. | SHAP pairs, summaries and per-flow latency | 5,6 |
| 13 | Aggregate and visualize | scripts/run_gap_evidence.py main 748–1102, scripts/make_tables.py main 32, src/evaluation/plotting.py, src/evaluation/statistical_tests.py | stage outputs, hypotheses and recorded audits | Merge tables, draw figures and calculate summaries. Outputs are mutable. | results/tables, results/graphs, hypotheses_outcome.csv | 1–8 |
| 14 | Review and communicate | scripts/check_outputs.py main 22, src/evaluation/evidence_validator.py run_all_validations 472, notebooks/QACS_IDS_Colab_and_Jupyter.ipynb | saved tables, manifest keys and audit records | Check selected contracts. Reader notebook presents outputs. Independent hash, metric and cohort checks still needed. | console verdict and research narrative | 1–8 |

For module inputs, control flow, output and roles see [modules](modules.csv) and [code](code.csv). [Function records](functions.csv) show source locations, signatures, executable assignments, conditions, exceptions, return expressions, assertions and detected calls. The [call edges](call_edges.csv) identify direct imports, local calls, methods on self and possible method matches. Inferred calls marked with a question mark need runtime confirmation. A method name can have several implementations. Framework discovery, decorators, callbacks, shell commands and dynamic dispatch make static absence insufficient to establish dead code. Controlled robustness modules are documented at the level of measurement, constraints and evidence integrity.

## 4. What is in the datasets

The inspection streamed both CIC ZIPs without extracting a dataset tree. It listed the nonstandard UNSW archive with the installed tar reader and read the two selected CSV payloads into memory. All three archive SHA-256 digests are in [files.csv](files.csv). The current CIC and UNSW byte digests match the existing archive audit despite changed historical filenames. [archives.csv](archives.csv) lists all 757 entries, including directory entries and the 737 out-of-scope UNSW members. Eighteen CSV members were profiled, including both versions of CIC. [label_counts.csv](label_counts.csv) contains the raw label counts. Archive-level UNSW totals combine the two inspected members only.

| Archive or member | Rows | Fields | Benign / attack | Quality and role |
|---|---|---|---|---|
| CIC-IDS2017.zip | 2,830,743 | 79 | 2,273,097 / 557,646 | 8 member reads to EOF with CRC checking. 200,000-row source or target cohort. |
| GeneratedLabelledFlows.zip | 3,119,345 parsed | 85 | Same nonempty counts plus 288,602 missing labels | Alternative with flow and network identifiers and timestamp. Not selected by the active configuration. |
| UNSW_NB15_training-set.csv | 175,341 | 45 | 56,000 / 119,341 | E3 source. No missing or infinite values found in the selected table. |
| UNSW_NB15_testing-set.csv | 82,332 | 45 | 37,000 / 45,332 | E1 target. No missing or infinite values found in the selected table. |
| ToN-IoT.zip | Unknown | Unknown | Unknown | Absent during the scan. Historical listing ended with truncated input. No valid directions established. |

The full CIC machine-learning table has 1,358 missing Flow Bytes/s values, 1,509 infinite Flow Bytes/s and 2,867 infinite Flow Packets/s values. There are 115 negative durations. The six-feature workflow recomputes packet rate from chosen primitives, so the full raw invalid counts cannot be applied directly to the selected sample. The alternative archive's Thursday morning web CSV contains 288,602 blank records. Matching its supplied MD5 confirms bytes only. It should not be merged with the other CIC representation as independent observations.

For duplicates I used full parsed rows including labels and identifiers where present, with numeric types normalized to float64 and 64-bit pandas row hashes. The estimate is 308,381 repeated rows in CIC, 288,803 in the alternative including the empty block, and zero in the two selected UNSW tables. This definition is sensitive to IDs, type conversion and rare hash collisions. It is different from repeated **model features**. A record ID can make two otherwise identical rows unique. Compare [splits.csv](splits.csv) with `src/data/preprocessing.py` lines 62–104 and 169–286. All 31 array groups have disjoint indices within group. That does not independently reconstruct feature-group hashes or rule out overlap across datasets.

CIC has 14 non-benign label categories. For example, DoS Hulk has 231,073 observations, PortScan 158,930, DDoS 128,027 and Heartbleed only 11. UNSW's test set includes 18,871 Generic, 11,132 Exploits, 6,062 Fuzzers and 44 Worms. Category names do not define a one-to-one cross-dataset taxonomy. The audit used Latin-1 for byte-preserving reads. Some source labels contain encoding artifacts, especially web categories. Retain original bytes and normalize display names separately. Per-column inferred dtypes, nulls, infinities and categories appear in the member table. Numeric counts, durations, category strings and labels serve different roles. Omit identifiers from the model.

### Which features actually reach the model

| Model field | CIC | UNSW | Transformation |
|---|---|---|---|
| flow_duration_s | Flow Duration | dur | Multiply CIC microseconds by 0.000001. Preserve UNSW seconds. |
| fwd_packets | Total Fwd Packets | spkts | Source-direction count under the mapping assumption |
| bwd_packets | Total Backward Packets | dpkts | Opposite-direction count |
| total_packets | derived | derived | forward + backward |
| packet_rate | derived | derived | total / max(duration, 0.000001) |
| fwd_bwd_pkt_ratio | derived | derived | forward / (backward + 1) |

These six inputs carry only three independent primitives. FE2 additionally derives packet difference, directional fractions and two log1p values. Byte counts await measurement-layer equivalence. Protocol is absent from the configured CIC table. ToN packet directions remain unverified. The six pair labels and 2,000-row cohort sizes in the compatibility report include ToN and the UNSW train-versus-test comparison. This is consistent with smoke-sized output, but its precise producer and mode are unresolved. The historical UNSW quality report combines members and is not a role-specific audit.

## 5. Model, risk and evaluation in plain English

**Sampling and split.** `src/data/ingestion.py` reads chunks and retains random-key samples across members so early files cannot fill the cap alone. The evidence runner fixes the sampling seed at 11, then varies model and split seed. Seeds therefore share underlying samples. Source splitting tries 64 grouped candidates, retaining classes and minimizing the sum of size and prevalence errors. The split is based on hashes of harmonised rows. It does not by itself separate hosts, sessions or collection days. Source-only fitting uses median imputation and robust scaling, roughly (value − median) / interquartile range. Categorical support uses mode imputation and ordinal encoding with unknown value −1. Current six-feature runs are numeric.

**Classifier.** A random forest averages class probabilities over decision trees. Balanced class weights give rarer labels more influence. With isotonic calibration, a monotone curve learned from the calibration subset converts raw scores into probabilities. The alternative Platt path uses logistic regression on clipped log odds. `scripts/run_pair.py` lines 87–125 try 0.05 through 0.99 in steps of 0.01, discard cutoffs above the source FPR cap and maximize macro F1 or recall. Ties favor proximity to 0.5. The cap applies to the source selection data. A new target distribution may exceed it.

**Configuration discrepancy.** The gap runner reads the wrong dictionary level at lines 343–350. Each of 28 saved run records specifies 100 trees, no maximum depth, a minimum leaf of one, balanced weighting and one worker. The baseline YAML specifies 200 trees, depth 20 and a leaf minimum of two. Do not change historical metadata to the intended configuration. Six pair-specific directories under `models/` describe **11 features**, whereas the active gap runs use six. The matching model directories for that analysis are under `results/runs/gap_evidence/`. [run_configs.csv](run_configs.csv) and [model_headers.csv](model_headers.csv) distinguish them. An early serialized scalar can describe a nested prototype tree rather than the fitted forest.

**Three signals.** U is binary entropy, −p log₂ p − (1−p) log₂(1−p). It peaks at 0.5, regardless of the classification cutoff. D is the clipped ratio of mean distance to the nearest source neighbours and a source reference 99th percentile, using k=5 and up to 50,000 reference points under the configured KNN path. V is violations divided by max(applicable rules, 1). Critical failures force inspection. Missing fields deactivate some rules. V can therefore be uninformative even for a large assigned weight. An optional autoencoder offers reconstruction-based scoring.

**Weight choice.** A simplex grid at step 0.1 provides 66 nonnegative triples summing to one before signal restrictions. For each, selection ranks finite risk scores and takes a quantile cutoff. It retains the lowest observed accepted error. Ties in scores and exclusion of invalid rows change achieved coverage. Averaging seed risks does not weight them by accepted count. G2 masks A1–A7 represent U, D, V, U+D, U+V, D+V and all three. An available signal can still receive zero weight.

**Metrics.** A true positive (TP) is a correctly identified attack, a false negative (FN) a missed one. FP is a benign row flagged as attack, TN a correctly labelled benign row. Accuracy is (TP+TN)/N, precision TP/(TP+FP), recall TP/(TP+FN), FPR FP/(FP+TN), FNR 1−recall. Attack F1 is 2TP/(2TP+FP+FN). Macro F1 averages that and the corresponding benign F1. ROC AUC measures ranking. The code reports average precision under the column pr_auc. Coverage is accepted/N, selective risk is wrong among accepted divided by accepted. An empty accepted set has undefined risk. Accepted recall ignores referred attacks, so also report referral workload and overall outcomes. PSI sums (target fraction−source fraction) × log(target fraction/source fraction) over bins. KS is the maximum distance between empirical cumulative distributions.

**Evidence and explainability.** Robustness checks describe controlled offline records, not real traffic validity. SHAP assigns feature contributions to the forest probability against sampled background rows. It does not by itself explain the calibrated probability, review decision or cause of an incident. The reliability code compares top-k overlap, cosine similarity, Spearman rank agreement and neighbours. Deletion fidelity subtracts the mean absolute score change under random masking from that under top-feature masking. Related features can become inconsistent when masked independently. The clean condition uses identical attribution arrays. A perfect score there is an identity check. The timing path samples individual costs for inference, risk and SHAP. RSS is process memory and differs from Python allocation tracking.

## 6. Recalculation and comparison with the stored evidence

### Main six runs

| Run | N | Threshold | True positives | Missed | False alarms | Accuracy | Recall | FPR | Macro F1 | ROC AUC | AP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1_s11 | 82332 | 0.42 | 9853 | 35479 | 1521 | 0.55060 | 0.21735 | 0.04111 | 0.50239 | 0.73718 | 0.74360 |
| E1_s22 | 82332 | 0.44 | 5381 | 39951 | 1087 | 0.50155 | 0.11870 | 0.02938 | 0.42208 | 0.71595 | 0.73071 |
| E1_s42 | 82332 | 0.55 | 5380 | 39952 | 1091 | 0.50149 | 0.11868 | 0.02949 | 0.42203 | 0.72215 | 0.73402 |
| E3_s11 | 200000 | 0.96 | 75 | 39348 | 7525 | 0.76563 | 0.00190 | 0.04686 | 0.43520 | 0.47689 | 0.18655 |
| E3_s22 | 200000 | 0.96 | 163 | 39260 | 8626 | 0.76057 | 0.00413 | 0.05372 | 0.43532 | 0.41438 | 0.16522 |
| E3_s42 | 200000 | 0.95 | 179 | 39244 | 10985 | 0.74886 | 0.00454 | 0.06841 | 0.43166 | 0.40214 | 0.16430 |

Classification scores were recalculated using confusion counts, the rank-sum formula with tied ranks for ROC AUC, and the sum of precision weighted by increments in recall for average precision. Applied to the six files in `results/predictions/`, the stored thresholds reproduce every binary decision. The maximum difference across the eight metrics is below 10⁻¹². Weighted category recall agrees with primary recall in every case. Source and target samples recur across seeds. Repeated seeds share underlying samples. [Cross checks](cross_checks.csv) and [cohort checks](cohorts.csv) document the comparisons.

**E3 disagreement is material.** At seed 11, the primary FPR is 4.6862% and the selective table's RF baseline FPR is 0.2697%. At seed 22 the values are 5.3719% and 0.8974%. At seed 42 they are 6.8410% and 18.2641%. The ablation FPR follows the latter series for all three seeds. A referral cutoff cannot explain a change in the unfiltered baseline FPR. An old E3 model is plausible given archived seven-feature runs, but the causal history of those specific CSV rows could not be proven. Do not mix the two series. E1 figures agree in these checks.

### Evidence hierarchy

| Check | Observed | Boundary |
|---|---|---|
| 123 CSVs with actual and predicted labels | [Prediction checks](prediction_checks.csv) include 121 prediction files and two Phase 2 error-only subsets. 74 have numerically matching rows in eligible small CSV summaries. | [Metric links](metric_links.csv) use all available common metrics among the selected fields. The other 49 comprise 28 mixed source files, 18 calibration cohorts, the two error subsets and one JSON-reported class-weight run. A missing CSV match alone does not imply an error. For the 60 Phase 3 files with separate calibrated probabilities, [calibrated checks](calibrated_scores.csv) independently confirm all decisions and match ranking metrics to 42 local summaries. The other 18 are calibration subsets. |
| 28 saved gap-run folders | All 84 stored calibration, selection and final-validation partitions have expected row counts, zero decision discrepancies and 28 matching final source macro F1 scores. | [Source checks](source_checks.csv) do not reconstruct fitting. Multiple versions coexist. The current configuration serialization matches a saved manifest digest for 11 of 28 folders. For the remaining 17, version differences and incomplete payloads prevent confirmation. |
| Three frozen experiment directories | All 53 listed checksums match at the expected relative paths. Macro F1 for each snapshot matches its JSON. | Verifies preserved bytes and recorded predictions, not original tuning history. |
| 29 manifests | 21 outside the archive consist of 13 completed, five marked running and three incomplete. Eight archived records include seven completed and one running. | Two older failures record a missing time symbol, one a model-hash conflict. A running flag on disk does not establish a live process. Several completed records only register five outputs. |
| Manifest output digests | Of 477 registered references, 276 have an exact digest somewhere in the scanned project. 201 are absent or changed. For the latest full E1 releases and E3 seed 42, 17/34 are found. E3 seeds 11 and 22 have 34/34. | Identical data at another path can match. Shared exports were not frozen. Hash drift does not prove tampering. See [hash checks](hash_checks.csv) and [manifests](manifests.csv). |
| 108 checkpoints | 72 current plus 36 archived E3. All 72 current files match their latest full manifest checksums, current feature order and reconstructed settings using saved archive metadata. Counters and selected flow fields match the table. | The manifest hashes the stored RF bytes. The checkpoint model identity hashes an in-memory object via Joblib. These are different schemes. The object identity is corroborated in pair records, not independently reconstructed from the model. |
| 14,400 current robustness records | No deployed count above its stated budget and no attempted-versus-valid-plus-invalid discrepancy. At tolerances 0.00001 relative and 0.000001 absolute, 14,385 modified feature vectors fail at least one total, rate or ratio identity. No original vector fails. | `scripts/run_pair.py` lines 1044–1085 construct a recomputed frame for pairing and separately serialize the returned series. The export fails internal consistency. This alone does not prove the model saw the inconsistent representation. |
| Attribution conditions | 62,501 stored pair rows, of which 45,963 have the current feature mapping and agree by group with the reported counts. All 16,538 other rows belong to E3. | Unique pair IDs alone do not remove stale cohorts. The modified condition uses 200 original IDs per seed and many more pairs. Stored identifiers alone cannot recalculate SHAP vectors. |
| 36,000 timing records | 18 groups of 2,000. All group counts, explanation fractions, mean total latency and p50/p95/p99 match. | Timing checks reproduce arithmetic, not wall-clock behavior on a fresh machine. |
| 432 JSON files | All parse with Python's permissive reader. 124 contain nonstandard numeric constants, including 29 manifest files. | [Strict JSON checks](json_checks.csv) identify portability risks. Rewriting an old JSON would change its digest. |

**Average cost by strategy.** Across six equally sized groups the mean total latency is 109.69 ms per observation for always-on, 82.29 ms for the risk trigger and 85.33 ms for the event trigger. The risk average is about 25.0% below always-on. The difference is larger on E1 (126.61 to 77.41 ms) than E3 (92.78 to 87.17 ms). The risk trigger explains 43.75% of E1 and 77.12% of E3 observations on average despite a source target of 20%. With the same sampled masks as the event policy, timing differences between those two cannot establish a better selection rule. The mean reported deletion gap is 0.04696 always-on and 0.02018 risk-triggered on different subsets. A quality-preservation comparison needs the same rows.

### Earlier phases and variants

| Evidence family | What happened | Interpretation |
|---|---|---|
| `results/phase2/` | Three seed-11 baseline records. E1 macro F1 0.46180 and 0.42166 in two runs. Historical E2 0.44787. | Separate run IDs and settings. The 75,361 false negatives and 33,672 false positives in the analysis exports are failure-only samples. |
| `results/phase3/initial_training/20261126T063412072194Z/` | Inventory, preparation and startup log, with empty training output folders. | No completion established for that attempt. |
| `results/phase3/initial_training/resumed_20261126T1335Z/` | Six candidate bundles with 12 prediction files. Three class weights per direction at seed 11. Target macro F1 ranges 0.42158–0.42200 for E1 and 0.44674–0.44800 for historical E2. | Source selection chose balanced_subsample and balanced respectively. Later output files matter because some configuration statuses still describe an earlier stage. |
| `results/phase3/stability/20261126T090219424004Z/` | 18 candidates and 39 prediction files. E1 balanced exploratory target F1 0.37703, 0.59527, 0.42137. The historical E2 log says none met the cap in every seed. | Direction and seed matter. Preserve the unsuccessful selection outcome. |
| `results/phase3/tree_comparison/20261126T095029647561Z/` | 24 trained alternatives and six exploratory E1 target outcomes. ExtraTrees balanced has zero attack recall at seed 42. HistGradientBoosting unweighted has 0.43272 recall and 0.12105 FPR at seed 22. | A high single-seed recall can accompany a high false-positive burden. These inspected targets cannot serve as fresh confirmation. |
| `results/phase4/` | 12 dry-run candidate rows with three index arrays, preprocessor and manifest per candidate. Seeds 22 and 42 only. | E3 sizes sum to 82,332. Verify the source role before using any partition. |
| `experiments/E1_baseline_v2/`, `E1-FE2/`, `E1-CW/` | Seed-11 macro F1 0.479324, 0.479622, 0.479315. Corresponding recall 0.192910, 0.193263, 0.192866. | The FE2 difference is about 0.00030 macro F1. It is insufficient to establish a robust improvement. Keep these legacy comparisons separate from the four-way primary runs. |

### Eight research questions and evidence

| Gap | Implementation files | Functions or classes | Tests | Experiment or settings | Evidence | Current status | Remaining work |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 · Transfer | scripts/run_all.py, scripts/run_pair.py, src/evaluation/metrics.py | load_harmonised_data, evaluate_target_pair, classification_metrics | tests/test_phase2_baselines.py, tests/test_gap_evidence.py | configs/experiment_config.yaml, scripts/run_gap_evidence.py | results/predictions/*.csv, results/tables/cross_benchmark_seed_metrics.csv, cross_benchmark_summary.csv in the same directory | Partial. Two directions with three seeds each. Primary metrics reproduce. H1 is inconclusive. | Restore four blocked directions only after data checks. Match within-domain controls and retain fresh holdouts. |
| 2 · Risk fusion | src/defense/uncertainty.py, domain_score.py, constraints.py, risk_fusion.py and src/evaluation/ablation.py | uncertainty, KNNDomainScore.score, ConstraintValidator.score, calibrate_weights_and_tau, run_ablations | tests/test_qacs_and_defense.py, tests/test_gap_evidence.py | scripts/run_gap_evidence.py run_one, configs/constraints.yaml | results/tables/ablation_results.csv, results/runs/gap_evidence/*/*/model/risk_config.json | Partial. 210 rows across seven masks. E3 all-row FPR conflicts with primary results. 22 risks undefined. H2 inconclusive. | Reconcile the underlying model versions and compare single signals at observed coverage. |
| 3 · Selective decisions | src/qacs.py, src/defense/selective_gate.py | QACSIDS.decide, evaluate_selective, compare_selective_methods | tests/test_qacs_and_defense.py, tests/test_gap_evidence.py | scripts/run_pair.py evaluate_target_pair and scripts/run_gap_evidence.py | results/tables/selective_results.csv, results/graphs/risk_coverage_*.png | Partial. 54 rows. Five of six groups lack mode labels. H3 adjusted p 0.6875 in the saved report. | Retain per-flow acceptance and model IDs. Reconcile E3, report workload and compare equal achieved coverages. |
| 4 · Robustness evidence | src/attacks/attack_checkpoint.py, query_budget.py, attack_evaluation.py, label_attack.py, score_attack.py, transfer_attack.py and src/evaluation/evidence_validator.py | QueryBudget, verify_checkpoint_hashes, validate_gap4 | tests/test_query_budget.py, tests/test_attack_accounting.py, tests/test_attacks_and_xai.py | scripts/run_pair.py and scripts/run_gap_evidence.py | results/checkpoints/E1 and E3, results/tables/attack_results.csv, attack_flow_results.csv and attack_validity.csv | Partial. 72 current configurations with consistent counters and hashes. Exported fields fail internal identities. H4 is descriptive only. | Preserve exact evaluation records, check clean paired baselines and verify serialization independently. |
| 5 · Attribution reliability | src/explainability/shap_explainer.py, reliability.py, shap_conditions.py and shap_pairing.py | RFShap.phi, deletion_fidelity, stability, consistency, SHAPPair.to_dict | tests/test_shap_conditions.py, tests/test_attacks_and_xai.py | scripts/run_pair.py evaluate_target_pair and scripts/run_gap_evidence.py | results/tables/shap_reliability.csv, shap_pair_counts.csv, shap_pair_manifest.csv | Partial. 24 summaries with 996–2,000 pairs each after filtering to current features. Mixed E3 identities. H5 lacks the declared test. | Store versioned attributions and background IDs. Treat identity comparisons as controls and account for repeated IDs. |
| 6 · Explanation cost | src/explainability/explanation_trigger.py, src/evaluation/latency_profiler.py | choose_tau_e, compare_strategies, LatencyProfiler, time_inference, PeakRSSSampler | tests/test_latency_percentiles.py, tests/test_gap_evidence.py | scripts/run_gap_evidence.py and configs/experiment_config.yaml | results/tables/xai_latency.csv, xai_latency_flows.csv, xai_capture.csv, results/graphs/xai_latency.png | Timing supported for saved sample. All 18 groups reproduce. Event and risk masks coincide. H6 fidelity preservation remains unproven. | Separate mask rules explicitly and measure comparable explanations and randomized timing order. |
| 7 · Source isolation | src/utils/leakage.py, src/data/preprocessing.py, src/models/calibration.py | require_source, FrozenPipeline, source_splits, build_source_four_way, ProbCalibrator.fit | tests/test_leakage_and_mapping.py, tests/test_gap_evidence.py | scripts/run_gap_evidence.py run_one and src/utils/experiment_manifest.py | results/processed/*_4way_split_manifest.json, results/reports/*leakage_audit.json, results/tables/leakage_audit_summary.csv | Source separation supported on the four-way path. Seven audit summaries pass. Legacy fitting and unlogged paths limit generalization. | Enforce role-specific guards, verify row identity and preserve a repeatability record. H7 also requires G8. |
| 8 · Measurement compatibility | src/data/feature_mapping.py, src/data/feature_mapping_cli.py, src/monitoring/population_drift.py | resolve_common_features, harmonise, make_labels, compat_report, psi | tests/test_leakage_and_mapping.py, tests/test_ingestion.py | configs/feature_mapping.yaml, configs/dataset_config.yaml | results/tables/feature_compatibility.csv, domain_shift_report.csv, results/runs/pair_feature_plan.json | Partial. CIC/UNSW selected headers support three primitives. Compatibility exports include ToN and 2,000-row cohorts. H7 cannot settle semantic equivalence. | Document collection assumptions for direction and units, distinguish synthetic studies and regenerate role-specific evidence with provenance. |

**Statistical reading.** H1 uses four within-versus-cross pairs and the code declines Wilcoxon testing below five. H2's complete-case pivot at nominal 0.8 leaves four rows because some signal subsets accept nothing. H3 compares the no-review baseline with nominal 0.8 QACS and reports adjusted p = 0.6875. This does not establish an improvement at fixed achieved coverage. `scripts/make_tables.py` lines 149–189 use descriptive shortcuts for H4–H7. In particular, two SHAP conditions suffice for its H5 label even if their values are identical. The stored cosine means are 1.000 for the clean identity control, 0.9395 for small noise, 0.7524 for cross-domain neighbours and 0.8587 for the controlled modified condition. Differences in pairing and repeated IDs limit inference. H7 combines two gaps even though role-audit passes alone cannot verify semantics or repeatability. The 5,000-draw bootstrap in `src/evaluation/statistical_tests.py` resamples a very small number of seeds. It cannot create independent datasets.

## 7. Provenance, duplicates and maintainability

- [Duplicate groups](duplicates.csv) cover 430 files in 164 byte-identical groups. Counting one copy per group would remove 266 duplicate instances, representing 1,372,924,031 bytes. These are hypothetical bytes based on repeated digests. Run-local copies can be essential for replication, and no deletion is recommended here.
- All 15 unqualified `results/processed/cic_s{11,22,42}_4way_*` files match the corresponding E3 UNSW arrays and preprocessors exactly. Their partitions total 175,341 rows. Use the fully qualified E1 and E3 files with matching manifests. Filename-based inference is unsafe for those copies.
- The nine model directories outside the gap-run tree include historical or ambiguous models. A ToN-labelled directory does not establish a valid real-data study. SHA-256 and nonexecuting header scans covered 187 raw and 51 compressed Joblib files. No fitted tree or estimator state was executed.
- Static production imports were not found for `src/data/alignment.py`, `src/data/stratified_sampling.py` or `src/models/ensemble.py`. They are experimental candidates. Tests and manual entry points can still use them. Historical snapshots, archives, package markers and test utilities have a purpose even when absent from the primary path.
- [Folder coverage](folders.csv) separates project and Git directories. The 14 empty project folders include early Phase 3 paths and empty per-run evaluation directories. The actual checkpoints live under `results/checkpoints/`. [Git metadata](git_inventory.csv) lists paths and sizes only. Caches include 96 pyc, two pyo and six pytest files. Generated caches have no paper-evidence role.
- The notebook has 24 Markdown and 15 code cells. It recomputes some metrics and reads saved outputs. The first cell of code handles repository discovery. Its final commands are commented. The [cell index](notebook.csv) uses one-based numbers. Old archive names appear in cells 23 and 38. The truncated literal in cell 35 is a glob prefix, not proof that its files are missing. An HTML export can predate the source notebook.
- [Figure notes](figures.csv) cover 22 general and eight Phase 2 PNGs. All decoded successfully. Three were also visually inspected. The macro-F1 plot displays E1 seed variability, the E3 seed-11 risk curve has a full-coverage point near 0.20 rather than the main error of 0.234365, and the XAI chart displays SHAP seconds and explained fractions. Validate all plots against the chosen release before submission.

## 8. Prioritized repair and validation plan

**Preserve the current evidence first.** Create a release index linking immutable data identities, source IDs, feature order, actual estimator parameters, threshold, model and calibrator digests, run IDs, commit and environment. Keep historic files and new outputs separate. Require exact row keys, population sizes and hashes in the release checker. This is feasible without claiming any new performance.

**Resolve comparisons before improving the model.** Separate real and synthetic roots, repair configuration lookup, reconcile the E3 ablation and selective series, and replace mixed pair exports with traceable subsets in a new release. Establish the exact inputs behind the consistency failures and preserve clean baselines. Preserve null metrics for zero coverage. Resolve the two failing tests and document the skip before calling the suite green. Limit each report to cohorts it can actually trace.

**Further experiments require permission.** If immutable evidence cannot recover G2–G3, repeat those comparisons under a single frozen source policy. G4 and G5 need a new audited evidence capture if evaluated records and contributions cannot be recovered. G6 needs independent repeated timing and matched quality comparisons for a stronger claim. A real within-dataset control is needed for H1. The four ToN directions require a valid archive and compatible features first. Any model selected after inspecting these targets requires an untouched confirmation cohort.

**Optional research.** Compare class weighting, source-only rare-class sampling, calibration choices and alternative representations on disjoint source partitions. Consider grouped or time-separated validation where identifiers exist. Report recall per category, balanced metrics, precision, false alarms, referral capacity and uncertainty. Evaluate latency under controlled device load and report p95 and p99 in addition to the mean. None of these changes guarantees better accuracy, generalization, robustness or explanation quality.

### Findings register

There are 38 entries, including 13 high, 20 medium, four low and one optional optimization. No critical defect was established. Severity reflects research and reproducibility impact. Some rows are limitations or risks, not proven software faults. [Detailed findings](issues.csv) contains causes, confidence, line references, proposed fixes and validation. [Work plan](work_plan.csv) covers every original file. Routine rows are preservation guidance, not evidence of a required code change.

| ID | Priority | Evidence status | Location | Finding |
| --- | --- | --- | --- | --- |
| 01 | High | Confirmed | scripts/run_gap_evidence.py · run_one 343–350, main 664 | Wrong configuration path |
| 02 | High | Confirmed | scripts/run_gap_evidence.py · _merge_table 217–227 and main 904–908 | Mixed SHAP lineages |
| 03 | High | Confirmed saved-data defect | scripts/run_pair.py · evaluate_target_pair 1044–1085 | Inconsistent modified records |
| 04 | High | Confirmed | src/evaluation/evidence_validator.py · validate_gap5 213–243 and validate_manifests 446–469 | Checker accepts mixed and changed outputs |
| 05 | High | Confirmed version drift | scripts/run_gap_evidence.py · run_one 617–627 and main 1046–1102 | Completed status precedes final output registration |
| 06 | High | Confirmed | scripts/run_all.py · main 62–68, 93–101, 138–142, 235, 253–343 | Configuration bypass and output collisions |
| 07 | High | Confirmed reporting gap | results/tables/selective_results.csv · E3, all seeds at 0.8 | Coverage and risk disagree with primary results |
| 08 | High | Confirmed | scripts/make_tables.py · main 79–136,149–189 | Decision rules are weaker than the claims |
| 09 | High | Confirmed design risk | src/models/ensemble.py · StackingEnsemble.fit 77–93, tune_ensemble 157–160 | Meta-model evaluation reuses its fitting rows |
| 10 | Medium | Confirmed | src/defense/constraints.py · ConstraintValidator.score 124–185 | Unavailable or failed rules can silently disappear |
| 11 | Medium | Confirmed | src/evaluation/ablation.py · run_ablations 39–60 | Inconsistent treatment of hard flags |
| 12 | Medium | Confirmed limitation | src/defense/risk_fusion.py · selective_risk_at_coverage 7–25, simplex_grid 29–36 | Coverage is a source quantile |
| 13 | Medium | Confirmed | src/explainability/explanation_trigger.py · compare_strategies 79–89 vs src/qacs.py decide | Study trigger and deployed trigger differ |
| 14 | Medium | Confirmed | src/explainability/reliability.py · consistency 48–54, deletion_fidelity 57–77 | Small sample error and limited interpretation |
| 15 | Medium | Confirmed limitation | scripts/run_pair.py · evaluate_target_pair 1260–1292 | Clean stability compares an array with itself |
| 16 | Medium | Confirmed risk | src/data/feature_mapping.py · make_labels 171–177 | Unknown labels become attack |
| 17 | Medium | Confirmed limitation | src/models/calibration.py · ProbCalibrator.fit 17–30 and scripts/run_pair.py 467–487 | Calibration roles are permissive |
| 18 | High | Confirmed limitation | results/tables/feature_compatibility.csv · rows 2–61 and domain_shift_report.csv | Compatibility table cannot certify the real cohorts |
| 19 | Medium | Confirmed | results/tables/ablation_results.csv · all groups except E1 seed 11 | Incomplete provenance and undefined risk |
| 20 | Medium | Confirmed | docs/gap_matrix.csv · Gaps 2–8, README.md lines 5–14 and docs/project_audit.md | Incompatible project histories |
| 21 | High | External blocker | configs/dataset_config.yaml · datasets.ton, results/dataset_audit/archive_integrity.csv row 4 | No usable ToN archive |
| 22 | Medium | Confirmed limitation | results/tables/main_results.csv · WITHIN rows 2–5 | Within-domain controls are untyped and incomplete |
| 23 | Medium | Confirmed test failures, cause unresolved | tests/test_audit_fixes.py · 90 and tests/test_phase3_tree_comparison.py candidate fit HistGradientBoosting | Two checks failed in the initial run |
| 24 | Low | Confirmed | Makefile · baselines, cross, risk, attacks and README.md 79 | Five seeds requested, three configured |
| 25 | Low | Confirmed | results/tables/shap_missing_conditions.csv · file body | Empty output has no schema |
| 26 | Medium | Confirmed limitation | src/monitoring/population_drift.py · psi 7–27 | Constant references yield zero PSI |
| 27 | Optional optimization | Confirmed | scripts/run_phase2_error_analysis.py · _write_markdown_reports 1783, run_analysis 2151 | Analysis and rendering share a 2,631-line file |
| 28 | Medium | Confirmed methodological limit | results/tables/cross_benchmark_seed_metrics.csv · all six rows | Poor cross-domain attack recall |
| 29 | Medium | Confirmed limitation | results/phase4/all_candidates.csv · rows 2–13 | Preparatory dry runs only |
| 30 | Medium | Confirmed data issue | Data_sets/GeneratedLabelledFlows.zip · Thursday morning CSV | An extra block contains 288,602 all-null rows |
| 31 | Medium | Confirmed limitation | scripts/run_gap_evidence.py · run_one 529–566 | Historical config digests are not all reproducible with the current payload |
| 32 | Medium | Confirmed design limitation | scripts/run_pair.py · evaluate_target_pair 839–854 and 1088–1114 | Reported success is unconditional on original detection |
| 33 | Low | Confirmed | src/evaluation/metrics.py · cost_metrics 41–73 | Serialization errors lose context |
| 34 | Medium | Confirmed | src/utils/io.py · save_json 22–28 and other JSON exporters | 124 files contain nonstandard numbers |
| 35 | Medium | Confirmed | scripts/smoke_test.py · module body 18–64 | Importing the module trains a synthetic model |
| 36 | High | Confirmed | results/tables/ablation_results.csv · E3 all 105 rows and selective_results.csv | E3 base classifiers are inconsistent across reports |
| 37 | Low | Confirmed | src/attacks/attack_evaluation.py · QueryCounter 108 and query_budget.py QueryBudget | Two counter interfaces remain |
| 38 | High | Confirmed identity conflict | results/processed/cic_s11_4way_train_idx.npy · cic_s{11,22,42}_4way_* | Misleading legacy split names |

## 9. Reading and validating the audit

All paths refer to the project root unless the link is an audit table. CSVs are UTF-8 with a byte order mark. A scope label of “full” describes the scan, not an assertion of correctness. The file and result indexes are programmatically constructed from observed contents, path context and reviewed module families. Inferred paths, producers and experimental contexts require a run manifest for confirmation. Numeric matches across tables may also occur by coincidence. No downloaded literature, outside code, permissions, license terms or external prior-art claims were verified. This is a local implementation and evidence audit.

| Audit table | Rows | Available fields |
| --- | --- | --- |
| [archives.csv](archives.csv) | 757 | Archive · Member · Bytes if indexed · Rows · Fields · Labels · Attack types · Nulls · Infinite · Repeated within member · New… |
| [calibrated_scores.csv](calibrated_scores.csv) | 60 | Prediction file · Calibrated ROC AUC · Calibrated AP · Decision discrepancies · Within-run metric matches including calibrate… |
| [call_edges.csv](call_edges.csv) | 1390 | Caller file · Caller · Line · Callee file · Symbol · Basis |
| [changes.csv](changes.csv) | 2 | Path · Observation · Bytes · Header hex · Purpose · Scope · Action |
| [checkpoints.csv](checkpoints.csv) | 108 | Path · Experiment · Seed · Family · Budget · State · Rows · Requested · Completed · Current mapping · Config rebuilt with lat… |
| [code.csv](code.csv) | 83 | File · Gaps · Purpose · Behavior · Input · Output · Use · Symbols · Internal imports · Other imports · Imported by · Test imp… |
| [cohorts.csv](cohorts.csv) | 6 | Run · Main and cross metrics agree · Category support · Category detections · Category weighted recall · Primary recall · RF … |
| [config_checks.csv](config_checks.csv) | 28 | Run · Configuration SHA256 using current YAML and saved archive fields · Matching manifests · Count |
| [coverage.csv](coverage.csv) | 1440 | Path · Coverage · Method · Limit or qualification · Bytes · SHA256 |
| [cross_checks.csv](cross_checks.csv) | 6 | Path · N · Threshold · Label discrepancies · Max diff 8 metrics · Main coverage · Selective at 0.8 coverage · Main risk · Sel… |
| [duplicates.csv](duplicates.csv) | 164 | SHA256 · Copies · Redundant bytes if only one copy needed · Paths |
| [environment.csv](environment.csv) | 16 | Dependency · Requirement · Installed · Satisfies |
| [figures.csv](figures.csv) | 30 | File · Size · Comparison reference · How to interpret · Inspection |
| [files.csv](files.csv) | 1440 | File path · Purpose · Functionality and observed contents · Input · Output · Dependencies · Research gap · Status and use · P… |
| [flow.csv](flow.csv) | 14 | Stage · Purpose · Implementation and lines · Inputs · Logic · Outputs · Gaps |
| [folders.csv](folders.csv) | 502 | Path · Direct files · Files below · Scope |
| [functions.csv](functions.csv) | 553 | File · Function or class · Purpose · Parameters or fields · Internal logic in source order · Return expressions or effects · … |
| [gaps.csv](gaps.csv) | 8 | Gap · Implementation files · Functions or classes · Tests · Experiment or settings · Evidence · Current status · Remaining wo… |
| [git_inventory.csv](git_inventory.csv) | 2983 | Path · Bytes · Scope |
| [hash_checks.csv](hash_checks.csv) | 530 | Register · Key · Expected SHA256 · Matching files or expected frozen path · Result |
| [issues.csv](issues.csv) | 38 | ID · Severity · Confidence · File · Function or line · Problem · Cause · Impact · Fix · Validation |
| [json_checks.csv](json_checks.csv) | 432 | File · Nonstandard numeric tokens · Counts |
| [label_counts.csv](label_counts.csv) | 33 | Archive · Raw label as decoded · Count · Fraction |
| [latency.csv](latency.csv) | 18 | Experiment · Seed · Strategy · N · Fraction explained · Mean ms · p50 · p95 · p99 · Matches · Distinct IDs |
| [lint.csv](lint.csv) | 12 | File · Line · Pyflakes diagnostic |
| [manifests.csv](manifests.csv) | 29 | Path · Experiment · Seed · State · Time · Commit · Registered · Hashes found anywhere · Matching model files · Current six-fe… |
| [metric_links.csv](metric_links.csv) | 123 | Predictions · Numerically matching tables · Matching file and CSV line numbers for available metrics (not proof of lineage) |
| [model_headers.csv](model_headers.csv) | 238 | Path · Encoding · Bytes · SHA256 · Module and type strings · Early scalar fields only · First strings |
| [modules.csv](modules.csv) | 55 | Module stem · Gaps · Purpose · Logic · Input · Output |
| [notebook.csv](notebook.csv) | 39 | Cell (1-based) · Type · Execution number · Outputs · Opening content · Referenced paths · Unresolved literal paths to check |
| [pairs.csv](pairs.csv) | 24 | Experiment · Seed · Condition · Reported pairs · Stored · Current mapping · Other mapping · Model identities · Distinct curre… |
| [prediction_checks.csv](prediction_checks.csv) | 123 | Path · N · TN · FP · FN · TP · Accuracy · Precision · Recall · FPR · F1 attack · Macro F1 · ROC AUC · Average precision |
| [results.csv](results.csv) | 1222 | Result file · Likely generator or artifact family · Experiment or context · Dataset or direction · Seed · Metrics or contents… |
| [run_configs.csv](run_configs.csv) | 28 | File · Experiment · Seed · Source · Target · Commit · Features · Trees · Depth (empty = unrestricted) · Leaf minimum · Class … |
| [source_checks.csv](source_checks.csv) | 84 | Run · Partition · N · TN · FP · FN · TP · FPR · Macro F1 · Threshold discrepancies · Manifest N match · Final macro match |
| [splits.csv](splits.csv) | 31 | Group · Arrays · Entries · Min · Max · Repeated indices · Missing if full zero-based range |
| [summary.csv](summary.csv) | 17 | Category · Count · Verified · Incomplete or limited · Problems or qualifications · Remaining work |
| [training.csv](training.csv) | 17 | File · Direct fit or backward lines · Purpose · Role |
| [work_plan.csv](work_plan.csv) | 1440 | File · Current problem or limitation · Required changes or maintenance · Implementation steps and checks · Impact addressed ·… |

# Remaining Gaps 2–5 Implementation Plan

## Objective

Convert the remaining research gaps from unsupported or partial claims into reproducible, externally reviewable evidence.
This plan does not promote a gap solely because code or unit tests exist.

## Frozen protocol

1. Use seeds 11, 22, and 42.
2. Use the existing source calibration, source selection, final-validation, and target-test partitions.
3. Keep target labels unavailable during threshold and policy selection.
4. Use identical target row IDs for every paired comparison.
5. Preserve flow groups and historical member/row identities.
6. Predeclare all gates in `configs/remaining_gaps.yaml`.
7. Run all E1-E6; ToN directions use only the separately verified processed-network archive. Never use the truncated raw ToN-IoT archive.

The approved ToN scope is `Data_sets/ToN-IoT-Processed-Network.zip`: its
23 network CSV members passed CRC checks and its SHA-256 is recorded in
`results/foundation/manifests/dataset_hashes.csv`. This does not validate or
replace the failed integrity result for `Data_sets/ToN-IoT.zip`.

## Integrity snapshot handling

Keep `results/foundation/manifests/protected_files.csv` as the original Phase 0
baseline. Intentional later edits will cause `00_verify.py` to report size/hash
mismatches; do not rerun `01_phase0_preserve.py` to hide those changes. Capture
and verify a separate snapshot of the current source tree with:

```powershell
python -B results/foundation/scripts/11_current_snapshot.py capture
python -B results/foundation/scripts/11_current_snapshot.py verify
```

The current snapshot covers source, scripts, configs, docs, models, and tests.
It preserves the historical Phase 0 manifests and does not certify experiment
results or dataset integrity.

## Gap 2: risk fusion

### Implementation

- Persist source out-of-fold probabilities and prediction errors.
- Fit U, D, and V on disjoint source groups.
- Compare U-only, D-only, V-only, all pairs, equal weights, and regularised fusion.
- Compute AURC, error AUROC/AP, highest-risk capture, calibration, and collapse.
- Freeze the candidate from source evidence before target testing.

### Completion gate

The fusion implementation is scientifically complete only when:

- mean AURC is at least 10% lower than the best single-signal control;
- the fusion score does not collapse;
- no target outcome influences weight or threshold selection;
- the benefit remains positive after paired uncertainty and group-disjoint resampling.

## Gap 3: false-alarm-aware selective prediction

### Implementation

- Separate automatic prediction, uncertainty referral, best single-signal referral, and fused-policy referral.
- Freeze thresholds on source selection data.
- Report accepted and overall FPR separately.
- Report accepted recall, automatic recall, attacks referred, attacks missed, and workload.
- Evaluate exact coverage and rank-based coverage independently.
- Keep hard-invalid flows separate from soft referral.

### Completion gate

The policy is complete only when it:

- exceeds the matched automatic baseline in automatic recall;
- stays within the 10% accepted-FPR limit at 80% coverage;
- stays within the 15% accepted-FPR limit at 95% coverage;
- has no hard-invalid acceptance;
- remains feasible in source-frozen and target-realised views.

## Gap 4: robustness

### Implementation

- Keep transfer, score, and label-only attacks under budgets 25, 50, 100, and 250.
- Count invalid perturbations against the budget before validity checks.
- Count deployed queries separately from surrogate or source-only work.
- Recompute derived features after primitive perturbations.
- Pair every degraded result with the clean version.
- Separate valid and invalid perturbations in all reported metrics.
- Use 200 target rows per attack configuration with source-derived bounds.

### Completion gate

A mild-noise condition passes only when:

- balanced accuracy loss is at most 5 percentage points;
- attack recall loss is at most 5 percentage points;
- FPR increase is at most 5 percentage points;
- valid perturbations remain physically and semantically valid;
- upper confidence bounds, not only mean values, remain acceptable.

## Gap 5: explanation reliability

### Implementation

- Explain at least 500 prespecified target records per run.
- Fix explained class and output scale.
- Verify numerical SHAP additivity.
- Compare repeated, unique, random, and distance-restricted neighbours.
- Report retained fraction, reused neighbours, unmatched rows, and distance bands.
- Add model-randomisation and background-randomisation controls.
- Report reliability separately for correct and incorrect decisions.
- Add held-out explanation-failure discrimination.

### Completion gate

Gap 5 is complete only when:

- all four conditions reach at least 500 usable matched pairs;
- additivity RMSE is at most 0.001;
- model-randomisation cosine is at most 0.50;
- held-out reliability scores discriminate explanation failures;
- correct and incorrect decisions are reported independently.

## Execution order

1. Generate and validate real source/target matrices.
2. Freeze Gap 2 weights and Gap 3 thresholds on source partitions.
3. Generate matched robustness and explanation records.
4. Run paired, Holm-corrected comparisons.
5. Invoke `evaluate_remaining_gaps(...)`.
6. Export status with reason codes and never overwrite negative evidence.

## Executable release command

### Single-command frozen replay

```powershell
python -B scripts/evaluate_remaining_gaps.py --replay
```

This reads the sealed E1/E3 runs, V3 Gap 1 checkpoints and parquet caches,
and the archived six-direction Gap 4 flow table. Outputs go under
`results/tables/remaining_gaps/`. Running without arguments checks these
tables once present. Use `--tables results/tables` to check the older release.

- Gap 2 checks exact duplicate feature groups across four source partitions.
  This cannot establish device/session independence. AURC uses eligible rows
  and seeded tie breaking. The configured A8 control stays in the gate.
  Group-weighted logistic regression is an additional source-fitted comparator.
- Gap 3 uses the gate's `source_calibrated` name for frozen policies.
  Automatic recall counts accepted true positives over all attacks.
  The separate target diagnostics use exact rank with seeded tie breaking
  and the inclusive 80th percentile. Ties can raise quantile coverage.
- Gap 4 measures 5% Gaussian duration noise with rates recomputed, retaining
  changed valid target pairs. Class-stratified paired resampling uses 2,000
  draws and the 97.5th percentile. This assesses measurement noise only.
- Gap 5 pairs each original input with its top-three-feature deletion for
  fidelity (absolute change in raw forest attack probability). Conditions
  use source final validation, noisy target, clean target and the first
  archived valid variant per target flow ID. Counts are distinct within
  each condition. Interventional TreeSHAP uses eight seeded training rows
  and the same background after shuffling leaf values within each tree.
  This is a separate replay from the historical 200-background study.
  Additivity compares attributions with raw forest probabilities. Correctness
  uses calibrated decisions. An absent correctness class has an undefined mean.

### Full training workflow

To generate new real all-direction evidence using the frozen seeds:

```powershell
python -B scripts/run_gap_evidence.py --experiments E1 E2 E3 E4 E5 E6 --seeds 11 22 42
```

This includes the query-limited attacks and SHAP stages and can be compute-intensive.
The runner hashes the processed ToN archive and checks its recorded 23-member CRC
audit before any ToN real-data run. It never uses the truncated raw archive.

After the evidence tables have been generated, run:

```powershell
python -B scripts/evaluate_remaining_gaps.py --tables results/tables
```

The command writes both machine-readable JSON and a CSV status table:

- `results/reports/remaining_gaps_status.json`
- `results/reports/remaining_gaps_status.csv`

No status is changed unless the evaluator receives the real evidence columns specified in
`configs/remaining_gaps.yaml`.

## Status interpretation

- `filled`: every predeclared gate passes with complete real evidence.
- `not_filled`: evidence is complete but misses at least one threshold.
- `blocked`: evidence is missing or invalid.

Enabling all six execution directions does not itself fill any scientific gap.
Previously reported E1/E3 results remain historical evidence; the ToN
directions require new real-data runs under the frozen protocol before they
can contribute to a complete six-direction release.

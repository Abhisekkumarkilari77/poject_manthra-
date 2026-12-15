# QACS-IDS implementation plan for the three remaining study limitations

15 December 2026 · Follow-up to the [Gaps 1–3 reassessment plan](GAPS_1_2_3_IMPLEMENTATION_PLAN.md)

**Start with evidence that already exists.** The detector can be checked on naturally invalid records today. Extending the original Gap 4 and Gap 5 comparisons requires matched records for four more directions. Testing transfer to independent networks requires fresh captures with documented provenance. These are separate decisions.

## Verified baseline

I checked the [Gap 4 archive](gap4/phase3/attack_flow_results.csv), [Gap 5 inventory](gap5/phase2/pair_inventory.csv) and all 18 frozen 200-tree runs through the [V3 loader](common_v3_loader.py). Each direction uses the same target features and labels for seeds 11, 22 and 42. The final column counts unmodified target records per seed. The three seeds gave identical counts.

| Direction | Source → target | Target rows | Target digest prefix | Inspected / hard-invalid |
|---|---|---:|---|---:|
| E1 | CIC → UNSW | 82,332 | `904be169d25c4bd4` | N/A (0 invalid) |
| E2 | CIC → ToN-IoT | 200,000 | `b78e6ff75c019828` | N/A (0 invalid) |
| E3 | UNSW → CIC | 200,000 | `769ef228d5774c05` | 7/7 |
| E4 | UNSW → ToN-IoT | 200,000 | `b78e6ff75c019828` | N/A (0 invalid) |
| E5 | ToN-IoT → CIC | 200,000 | `867e7e74eb4d9298` | 8/8 |
| E6 | ToN-IoT → UNSW | 82,332 | `904be169d25c4bd4` | N/A (0 invalid) |

Every naturally invalid row was labelled benign and had the same six-feature vector, including a duration of approximately −1 microsecond. The source of that measurement error is unknown. The repeated decisions give evidence for **one observed invalid pattern**. The two CIC samples may reuse original records. Keep the two denominators separate.

The [Gap 4 results](gap4/GAP4_V3_SCIENTIFIC_VALIDATION_REPORT.md) contain 14,400 valid records across 72 configurations, with zero invalid records. The [Gap 5 report](gap5/GAP5_V3_SCIENTIFIC_VALIDATION_REPORT.md) covers 24 run-by-condition cells and 18,000 paired comparisons. Both studies cover E1 and E3 only. The original [research hypotheses](../../docs/hypotheses.yaml) retain their existing scope and verdicts.

## 1. Measure the missing ToN-IoT coverage

**Goal.** Make it clear which comparisons can be reproduced for E2, E4, E5 and E6. All twelve additional model runs loaded successfully. Models alone cannot supply the missing paired observations.

1. Create a separate proposed workspace at `results/v4/boundaries/`. In `inventory.py`, write one row per direction and seed to `run_inventory.csv`. Include source, target, full cohort digest, feature order, fitted tree count, model and policy hashes, split checks, and the [ToN-IoT mapping](gap1/feature_mapping_v3.yaml). Check [archive recovery](gap1/recovery.json) against the network-only data used by V3. Record missing historical hashes explicitly.
2. In `coverage.py`, inventory existing records by study, direction, seed and condition. Mark rows as verified, missing or excluded with a reason. Reject duplicated keys, inconsistent model identities, unmatched original row IDs and invalid records in the valid-only analysis. Use E1/E3 to verify that the inventory reproduces the counts above. Keep missing comparisons out of denominators.
3. For Gap 4, use only existing, verified evaluation records. Report numbers eligible, inspected and automatically accepted by direction and seed. Separate cases the clean detector already missed from those initially detected and accepted. For any new archived evidence, check the [integrity criteria](gap4/phase2/integrity_audit.json) and preserve the original endpoint definitions. Where evidence is unavailable, record `unmeasured`.
4. For Gap 5, follow the [paired SHAP protocol](gap5/H5_PROTOCOL.md). Keep the same 200-row source-training background within each model, matched target references, input hashes and attribution checks. Source identity, ordinary noise and source-neighbour diagnostics can be evaluated separately. A full replication also requires the archived condition paired to the same target IDs. Do not use a proxy condition to fill that cell.
5. The 12 additional runs would require 48 cells for full Gap 5 coverage. At most 36 are control cells and 12 require matched archived data. Fix the analysis family before examining new outcomes. If repeating all eight contrasts for each of the four additional directions, apply Holm correction to those 32 planned tests, with a separate family for grouped sensitivity. Preserve the original 16-test analysis. Report the control's unmatched change magnitude as a limitation.

**Completion criterion.** Publish a direction-by-condition matrix in `coverage.csv`. Claim six-direction coverage for a study only after all required cells for that study are verified. Control-only results can be reported separately while the original comparison remains at 2/6.

## 2. Account for repeated cohorts and obtain independent evidence

**Goal.** Distinguish variation between training seeds from variation between networks.

1. In `cohorts.py`, build `cohort_registry.csv` using the [project digest](../../src/evaluation/cohort_evidence.py), dataset, archive, site, time interval, sensor and capture identifier where available. Record missing provenance as unknown. The four observed target digests describe four samples drawn from three benchmarks. E1/E6 reuse UNSW and E2/E4 reuse ToN-IoT. E3/E5 use different CIC samples with 19,215 shared six-feature groups after rounding to six decimals. Shared feature values alone cannot establish row identity.
2. Use the [CIC member list](gap3/phase1/cic_archive_overlap.csv) when writing the paper. It lists eight CSV files spanning five weekday names. The [earlier audit](gap3/phase1/phase1_summary.json) describes these as eight capture days. File count cannot establish the number of independent captures.
3. Within each direction, aggregate repeated comparisons by target digest, original row ID and seed, then average across available seeds for that row. Preserve condition pairing. Repeat with one vote per six-decimal feature group. Reproduce 597 row IDs and 224 groups for E1, and 598 IDs and 435 groups for E3. Bootstrap whole analysis units, preserve paired records and label intervals as conditional on the sampled cohort. Keep `independent_cohorts_n = 1` per direction.
4. For future validation, obtain independent captures with authorized use, distinct provenance, compatible units, label definitions and documented absence of training overlap. Define the site or capture as the unit according to the claim. Before accessing outcomes, choose a practical effect size, power, error rate and multiplicity correction. Use them to determine the required number of independent units. Freeze all models, operating thresholds and the protocol. Report results for each new unit and uncertainty across units when adequately powered.

**Completion criterion.** The registry and grouped sensitivity analysis address repeated observations now. A multi-site claim remains open until independently collected data meet the planned requirements. Extra seeds and random splits cannot satisfy this criterion.

## 3. Separate invalid-input handling from the Gap 4 outcome

**Goal.** Verify the inspection policy without changing the original experiment. Use three separate populations in `invalid_input_audit.csv`.

| Population | What to measure | Result of the baseline check |
|---|---|---|
| Unmodified target samples | Count invalid rows from the raw measurements, then check the detector decision | E3 inspected 7/7 and E5 inspected 8/8 per seed. One feature pattern across both samples |
| Fixed software test cases | Check validator, inspection and explanation flags against independently assigned expectations | All 18 runs passed six cases each, including three critical cases per run |
| Original Gap 4 archive | Count invalid final observations and divide inspected invalid observations by that count only if positive | 0 invalid out of 14,400 records. Invalid capture is undefined |

1. Implement `invalid_input_audit.py` using the [rule file](../../configs/constraints.yaml), [validator](../../src/defense/constraints.py) and [decision function](../../src/qacs.py). On the six available columns, two critical rules cover duration and both packet counts. The packet-rate rule is conditional and soft. Byte and protocol rules lack the required columns. Ensure the reference labels for the test cases are independent of the detector's own output.
2. For unmodified records, preserve the raw values and existing labels. Record total rows, nonfinite rows, hard-invalid rows, soft-only rows, distinct invalid feature groups, inspected invalid rows and missed invalid rows. Include the input digest, experiment, seed and rule. Mark zero denominators as null with a reason. Preserve any processing failures in the audit.
3. For software verification, retain the two valid controls, three single-field critical violations and one soft-only case in the appendix. Check that every expected critical violation is flagged, inspected and marked for explanation. Verify the soft-only case separately. A valid input can still be inspected for other reasons. Add boundary-value tests around zero, missing data and schema errors with explicit expected behavior. Record unsupported cases separately.
4. Reconcile the existing [validator comparison](gap4/tests/test_v3_gap4.py) with the [end-to-end smoke test](../../tests/test_qacs_and_defense.py). The former checks implementation agreement. The latter uses a small synthetic model. The appendix adds a direct check of the 18 saved model runs. None of the test cases belongs in the original Gap 4 archive.

**Completion criterion.** The defensive software check passes if there are no critical misses, no unexpected critical flags on controls and no unexplained discrepancies. The research endpoint remains unmeasured until an eligible independent evaluation archive contains invalid observations under a documented matching protocol. Keep the original result as N/A.

## Delivery order and paper wording

1. Save the run inventory, coverage matrix, cohort registry and invalid-input audit. Check all 18 keys, duplicate handling, missing-cell reporting, and null rates for empty denominators.
2. Reproduce the E1/E3 summaries and grouped sensitivity analysis. Add any fully verified comparison data as a separate follow-up. Check protected-file hashes and preserve historical hypothesis tables.
3. Publish `BOUNDARIES_REPORT.md` with separate columns for observed evidence, software checks and evidence still needed. Update the paper and slides together after review.

Suggested wording for the limitations section follows.

> The robustness and paired explanation studies cover CIC-IDS2017 and UNSW-NB15 in both transfer directions. Each direction reuses one target sample across three training seeds. No invalid observations occurred among the 14,400 archived robustness records, so their inspection rate could not be estimated. In a separate check of unmodified CIC-IDS2017 data, the system inspected all seven and eight invalid records in the two target samples, respectively. All shared one negative-duration feature pattern. Broader conclusions require more diverse invalid observations and independently collected evaluation data.

## Reproduce the baseline check

Run this PowerShell block from the repository root with the project environment active. The check reads local frozen models, target samples and existing tables. It prints findings and verifies protected-file hashes. The proposed V4 files above are future deliverables.

<details>
<summary>PowerShell and Python verification used for this plan</summary>

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
@'
import numpy as np
import pandas as pd
from results.v3.common_v3_loader import (
    FEATURES_6, iter_all_18_bundles, snapshot_protected_files,
)
from src.evaluation.cohort_evidence import sample_digest

before = snapshot_protected_files()
h4 = pd.read_csv("results/v3/gap4/phase3/attack_flow_results.csv")
h5 = pd.read_csv("results/v3/gap5/phase2/pair_inventory.csv")
counts = h4.groupby(["experiment", "seed", "attack_type", "budget"]).size()
assert len(counts) == 72 and counts.eq(200).all()
assert h4.perturbation_valid.eq(True).all() and h4.invalid_count.eq(0).all()
assert set(h4.experiment) == set(h5.experiment) == {"E1", "E3"}
assert len(h5) == 24 and h5.n_pairs.sum() == 18000
print("H4 unique IDs and feature groups by direction")
print(h4.groupby("experiment")[["orig_flow_id", "target_group_hash"]].nunique())

# Fixed validator inputs. These deliberately isolate individual fields.
cases = pd.DataFrame([
    [1, 2, 1, 3, 3, 1], [0, 0, 0, 0, 0, 0], [-1, 2, 1, 3, 3, 1],
    [1, -1, 1, 3, 3, 1], [1, 2, -1, 3, 3, 1], [1, 2, 1, 3, -1, 1],
], columns=FEATURES_6, dtype=float)
expected = np.array([False, False, True, True, True, False])
runs, patterns, cic = {}, set(), {}
for exp, src, tgt, seed, bundle, test in iter_all_18_bundles():
    system, x, y = bundle["system"], test.raw, np.asarray(test.y)
    assert list(x.columns) == FEATURES_6 and np.isfinite(x.to_numpy()).all()
    assert len(system.clf.estimators_) == 200 and (exp, seed) not in runs
    digest = sample_digest(x, y)
    runs[exp, seed] = digest
    mask = x[FEATURES_6[:3]].lt(0).any(axis=1).to_numpy()
    v, hard = system.val.score(x)
    assert np.array_equal(hard, mask)
    invalid = x.loc[mask]
    n = len(invalid)
    inspected = 0
    if n:
        d = system.decide(invalid)
        inspected = int((~d["accept"]).sum())
        assert d["hard_invalid"].all() and d["explain"].all()
        assert inspected == n and (y[mask] == 0).all()
        assert invalid["flow_duration_s"].lt(0).all()
        patterns.update(invalid.itertuples(index=False, name=None))
    print(exp, seed, tgt, len(x), digest[:16], "inspected / invalid",
          f"{inspected}/{n}" if n else "NA", "soft only", int(((v > 0) & ~hard).sum()))
    if tgt == "cic" and seed == 11:
        cic[exp] = x.astype("float64").round(6).drop_duplicates()
    d = system.decide(cases)
    assert np.array_equal(d["hard_invalid"], expected)
    assert (~d["accept"][expected]).all() and d["explain"][expected].all()
    assert (d["V"][:2] == 0).all() and d["V"][-1] > 0

assert set(runs) == {(f"E{i}", s) for i in range(1, 7) for s in (11, 22, 42)}
assert all(len({runs[e, s] for s in (11, 22, 42)}) == 1 for e, _ in runs)
print("Distinct target digests", len(set(runs.values())))
print("Shared CIC feature groups", len(cic["E3"].merge(cic["E5"], on=FEATURES_6)))
print("Natural invalid patterns", patterns)
assert before == snapshot_protected_files()
print("Protected files unchanged", len(before))
'@ | python -B -u -
```

</details>

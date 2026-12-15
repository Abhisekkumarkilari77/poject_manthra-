# QACS-IDS Methodological Boundaries Report (`results/v4/boundaries/`)

**Audit date:** 2026-12-15  
**Scope:** Independent boundary audit of the 18 frozen 200-tree QACS-IDS runs (`E1`–`E6` × seeds `11, 22, 42`), Gap 4 & Gap 5 ToN-IoT coverage, cohort provenance / grouped sensitivity, and invalid-input handling across three distinct populations.  
**Integrity:** All `164` protected files (`src/`, `scripts/`, `configs/`, `docs/`, `models/`, `tests/`), V3 results, V4 reassessment, V5 artifacts, and historical hypothesis outcomes remain unmodified.

---

## Executive Summary Table: Observed Evidence vs. Software Checks vs. Evidence Still Needed

| Limitation | Observed Evidence | Software Checks | Evidence Still Needed |
|---|---|---|---|
| **1. Missing ToN-IoT Coverage (Gap 4 & Gap 5)** | `18/18` frozen 200-tree models loaded cleanly (`run_inventory.csv`, `split_group_disjoint = True`). Gap 4 has `6/18` run cells verified (`E1`, `E3`; `14,400` rows, `0` invalid). Gap 5 has `24/72` cells verified (`E1`, `E3`; `18,000` paired comparisons). `E2, E4, E5, E6` are explicitly marked `unmeasured` (`12/18` Gap 4 cells, `48/72` Gap 5 cells). | `inventory.py` & `coverage.py` enforce key uniqueness, schema validation, and exclude `unmeasured` cells from denominators (`coverage.csv`). | Matched `200`-tree Gap 4 perturbation archives and matched Gap 5 SHAP pairs for `E2, E4, E5, E6` (up to `36` control cells + `12` archived adversarial cells for Gap 5). |
| **2. Repeated Cohorts & Seed Reuse** | The 18 runs evaluate `4` distinct target cohort digests across `3` benchmarks (`cohort_registry.csv`): `unsw` (`82,332` rows, `40,690` 6-feature groups, `E1,E6`), `ton` (`200,000` rows, `81,419` groups, `E2,E4`), `cic` (`200,000` rows, `112,371` groups, `E3`), `cic` (`200,000` rows, `112,483` groups, `E5`). `E3` and `E5` share `19,215` 6-decimal feature groups. `independent_cohorts_n = 1` per direction. | `cohorts.py` aggregates Gap 4 evasion (`budget = 250`) by unique `orig_flow_id` (`597` in `E1`, `598` in `E3`) and by unique 6-feature group (`224` in `E1`, `435` in `E3`) in `grouped_sensitivity.csv`. | Fresh, independently collected network captures with documented provenance, compatible units, verified absence of training overlap, and pre-registered sample-size / power targets. |
| **3. Invalid-Input Handling Separation** | **(a) Unmodified targets:** `E3` (`7/7`, `100%`) and `E5` (`8/8`, `100%`) inspected all naturally invalid benign rows (all sharing `1` negative-duration pattern); `E1, E2, E4, E6` had `0` invalid rows (`invalid_capture_rate = NaN`). **(b) Gap 4 V3 archive:** `0` invalid rows out of `14,400` (`NaN`). | **(c) Fixed 6-case software fixture:** All `18/18` frozen models flagged `3/3` critical violations (`missed_invalid_rows = 0`), flagged `1` soft-only violation, and kept both valid controls clean (`invalid_capture_rate = 1.0`). | Independent evaluation archive containing diverse invalid observations under a pre-registered matching protocol before claiming an empirical invalid-input capture rate. |

---

## 1. Run Inventory & Missing ToN-IoT Coverage

- **Run Inventory ([`run_inventory.csv`](run_inventory.csv)):** `18` rows (`E1`–`E6` × seeds `11, 22, 42`), all `200` estimators, `6` features in canonical order (`flow_duration_s,fwd_packets,bwd_packets,total_packets,packet_rate,fwd_bwd_pkt_ratio`), `split_group_disjoint = True` across all `18` runs. ToN-IoT runs (`E2, E4, E5, E6`) use the `23`-member network-only recovery (`ton_mapping_sha256 = 28b96fd57ec80aa5c5c4a758b24644af59f89ac5b0cbfa08b98cbf21b984e97a`). `E2` and `E4` report `model_hash = historical_missing` where legacy checkpoint hashes were not recorded.
- **Coverage Matrix ([`coverage.csv`](coverage.csv)):** `90` rows (`18` Gap 4 direction×seed cells + `72` Gap 5 direction×seed×condition cells):
  - **Gap 4:** `6` `verified` (`E1, E3` × `3` seeds = `7,200 + 7,200 = 14,400` valid rows, `0` invalid rows); `12` `unmeasured` (`E2, E4, E5, E6`).
  - **Gap 5:** `24` `verified` (`E1, E3` × `3` seeds × `4` conditions = `9,000 + 9,000 = 18,000` pairs); `48` `unmeasured` (`E2, E4, E5, E6`).

---

## 2. Cohort Provenance & Grouped Sensitivity

- **Cohort Registry ([`cohort_registry.csv`](cohort_registry.csv)):** `4` distinct target cohort digests across the `18` runs; `independent_external_capture = False` and `independent_cohorts_n = 1` for all `4` cohorts. `E3` and `E5` CIC target samples share `19,215` 6-decimal feature groups.
- **Grouped Sensitivity ([`grouped_sensitivity.csv`](grouped_sensitivity.csv)):** At `budget = 250` in Gap 4 (`E1` and `E3`):

| Experiment | Attack Type | Unique Flow IDs | Mean Evasion (Flow ID) | Unique 6-Feature Groups | Mean Evasion (6-Feature Group) | `independent_cohorts_n` |
|---|---|---:|---:|---:|---:|---:|
| `E1` | `transfer` | 597 | 0.2563 | 224 | 0.3083 | 1 |
| `E1` | `score` | 597 | 0.7111 | 224 | 0.9549 | 1 |
| `E1` | `label` | 597 | 0.5101 | 224 | 0.9027 | 1 |
| `E3` | `transfer` | 598 | 0.1154 | 435 | 0.1586 | 1 |
| `E3` | `score` | 598 | 0.8687 | 435 | 0.8568 | 1 |
| `E3` | `label` | 598 | 0.5970 | 435 | 0.5803 | 1 |

---

## 3. Invalid-Input Handling Audit ([`invalid_input_audit.csv`](invalid_input_audit.csv))

Across `42` audit rows covering three separate populations:
1. **`unmodified_target_sample` (`18` rows):** `E3` (`7/7` hard-invalid rows inspected per seed, `1` distinct pattern, `invalid_capture_rate = 1.0`) and `E5` (`8/8` hard-invalid rows inspected per seed, `1` distinct pattern, `invalid_capture_rate = 1.0`). `E1, E2, E4, E6` contain `0` hard-invalid rows (`invalid_capture_rate = NaN`, `denominator_status = zero_hard_invalid_rows_in_target_sample`).
2. **`fixed_software_test_cases` (`18` rows):** All `18` runs passed the 6-case fixture (`3/3` critical violations inspected & flagged for explanation, `0` missed critical rows, `1` soft-only violation flagged, `2` valid controls clean).
3. **`gap4_v3_archive` (`6` rows):** `0` hard-invalid perturbations out of `14,400` archived rows (`2,400` per direction×seed; `invalid_capture_rate = NaN`, `denominator_status = zero_invalid_perturbations_under_source_bounds`).

---

## Suggested Limitations Wording for Paper & Slides

> The robustness and paired explanation studies cover CIC-IDS2017 and UNSW-NB15 in both transfer directions. Each direction reuses one target sample across three training seeds. No invalid observations occurred among the 14,400 archived robustness records, so their inspection rate could not be estimated. In a separate check of unmodified CIC-IDS2017 data, the system inspected all seven and eight invalid records in the two target samples, respectively. All shared one negative-duration feature pattern. Broader conclusions require more diverse invalid observations and independently collected evaluation data.

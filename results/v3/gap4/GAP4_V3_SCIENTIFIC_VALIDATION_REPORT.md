# Gap 4 V3 — Complete Scientific Validation Report

**Date:** 2026-12-14  
**Scope:** `CIC-IDS2017` (`E1` source, `E3` target) and `UNSW-NB15` (`E3` source, `E1` target) across the `6` sealed `200`-tree Schema 2 runs (`seeds 11, 22, 42`); `ToN-IoT` excluded.  
**Protected-file verification:** `164 / 164` protected files unchanged (`manifests/protected_files_verification.json`).

---

## 1. Phase 1 — Clean-Baseline Cohort Audit (`phase1/clean_cohort_counts.csv`)

Replaying all 6 sealed `200`-tree models on clean target traffic confirms:
- **E1 (`cic -> unsw`, 45,332 attacks):** `129–3,788` attacks detected & accepted (`Stratum A`), `1,586–9,723` detected & inspected (`Stratum B`), `35,480–39,975` already missed (`Stratum C`).
- **E3 (`unsw -> cic`, 39,423 attacks):** `46–201` attacks in `Stratum A` (`0.12%–0.51%` recall), `0–1` in `Stratum B`, `39,221–39,377` already missed (`Stratum C`).

---

## 2. Phase 2 — Derived-Feature & Budget Integrity Audit (`phase2/integrity_audit.json`)

Eliminated `AUDIT_20261213` Issue `#03` (`14,385/14,400` arithmetic errors in V1/V2 exports) by recomputing derived features prior to scoring and export (`validate_robustness_package.py`):
- **Total rows validated:** `14,400` (`72` configs × `200` flows)
- **Arithmetic identity violations (`total_packets`, `packet_rate`, `fwd_bwd_pkt_ratio`):** `0`
- **QueryBudget violations & duplicate keys:** `0`

---

## 3. Phases 3 & 4 — 72-Config Grid & Transition Metrics (`phase3/attack_summary.csv`, `phase4/transition_and_capture_metrics.csv`)

Across all `72` configurations (`transfer`, `score`, `label` × `Q ∈ {25, 50, 100, 250}`):
- **Valid perturbation rate:** `100.0%` (`n_invalid = 0` under source-projected bounds, so invalid-flow capture is explicitly `"untested"` rather than claimed as `100%`).
- **E1 (`cic -> unsw`) unconditional valid silent evasion vs. QACS inspection capture:**
  - `transfer` (`Q=25..250`): `25.5%` silent evasion, **`74.5%` blocked by `Inspect`**
  - `score` (`Q=25 -> 250`): `58.8% -> 71.2%` silent evasion, `41.2% -> 28.8%` blocked by `Inspect`
  - `label` (`Q=25 -> 250`): `51.5% -> 51.2%` silent evasion, `48.5% -> 48.8%` blocked by `Inspect`
- **E3 (`unsw -> cic`) unconditional valid silent evasion vs. QACS inspection capture:**
  - `transfer` (`Q=25..250`): `11.5%` silent evasion, **`86.5%` blocked by `Inspect`**
  - `score` (`Q=25 -> 250`): `66.3% -> 86.8%` silent evasion, `33.7% -> 13.2%` blocked by `Inspect`
  - `label` (`Q=25 -> 250`): `57.8% -> 59.7%` silent evasion, `42.0% -> 40.3%` blocked by `Inspect`
- **Conditional new evasion (`Stratum A` only):** Average `Stratum A` count per `200`-flow sample is `5.33` (`E1`) and `1.0` (`E3`), confirming that most unconditional evasion reflects pre-existing `Stratum C` misses (`98%–100%` RF evasion).

---

## 4. Phase 5 — Inferential `H4` Statistical Results (`phase5/h4_statistical_results.csv`)

Paired across matched `orig_flow_id`s (`n=597` E1, `n=598` E3; seeds averaged within flow, Holm-Bonferroni corrected):
- **H4a (Budget scaling `Q=25..250`):** **Significant for `score`** in both directions (`E1`: `0.5879 -> 0.7111`, `p_holm = 9.00e-09`; `E3`: `0.6639 -> 0.8687`, `p_holm = 1.72e-27`). Not significant for `label` (`p_holm = 1.0`, `0.338`) or constant 1-shot `transfer`.
- **H4b (Attack-type difference at `Q=250`):** **Highly significant** in both directions (`E1`: `p_holm = 8.41e-62`; `E3`: `p_holm = 1.06e-143`).
- **H4c (QACS `Inspect` blocking vs. Ungated RF at `Q=250`):** **Highly significant** across all `6` `(direction, attack_type)` pairs (`p_holm <= 3.02e-18`), blocking `26.4%–74.4%` (`E1`) and `13.1%–86.5%` (`E3`) of RF evasions.

**H4 Scientific Conclusion:** **Qualified Support** — `H4` is statistically supported for `score` budget scaling, attack-type differences, and QACS inspection blocking (`9/12` tested contrasts `p_holm < 0.05`), with explicit limitations: `0` invalid flows generated under source bounds, small `Stratum A` size (`1.0–5.33`), and `independent_cohorts_n = 1` per direction.

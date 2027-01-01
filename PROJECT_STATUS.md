# QACS-IDS — Project Status

_Last updated: 2026-12-29. Sections 1 to 4 describe the clean-up of 24 December and are kept as history._

This file records what was done to clean up, merge, and verify the project in
this round of work. It covers branch state, what was removed, how the merge
was done, and the full verification results.

---

## 1. Branches

Only two branches exist, local and remote, fully in sync:

| Branch | Latest commit | Purpose |
|---|---|---|
| `main` | `b40cb62` — Merge branch 'final-gap-resolution' | Clean, mergeable branch |
| `final-gap-resolution` | `70e96a5` — Fill G3 with a safety margin; strengthen G6 with a faster risk score | Active working branch |

No stray branches on GitHub. Nothing ahead or behind on either side.

---

## 2. Cleanup done on `main` (commit `eb0891a`)

Removed the old three-dataset, eight-gap pipeline that the project moved on
from, since it was superseded by the two-dataset (CIC-IDS2017 + UNSW-NB15)
`src/xids` system. **283 files changed, 364,621 deletions.**

Removed:
- `AUDIT_20261213/` (entire folder)
- `ALL_PHASE_DATA.md`, `CSV_DATASET_AND_VARIABLE_ANALYSIS.md`, `Makefile`
- 9 old config YAMLs (`constraints.yaml`, `dataset_config.yaml`,
  `experiment_config.yaml`, `feature_mapping.yaml`, `model_config.yaml`,
  `remaining_gaps.yaml`, `track_b_features.yaml`, `unified_experiment.yaml`,
  `v9_config.yaml`)
- ~16 old docs
- `experiments/` and `models/` folders entirely (including the ToN-IoT
  artifact `models/ton_s11/`)
- `src/attacks/`, `src/defense/`, `src/evaluation/`, `src/explainability/`,
  `src/models/` (entire folders), `src/qacs.py`
- 12 old `src/data/*.py` files, 4 old `src/utils/*.py` files
- 24 old `scripts/*.py` files
- 22 old root-level `tests/*.py` files

Kept: the 4 files still genuinely used outside `src/xids`
(`src/data/ip_bytes.py`, `src/utils/label_vault.py`, `src/utils/leakage.py`,
`src/monitoring/population_drift.py`), the two dataset archives, `notebooks/`,
and `models/ton_s11/` (left for now, flagged as unused).

Verified before committing: no active `src/xids`/dataset path was touched, and
the surviving `src/` tree had no broken imports.

Pushed to `origin/main`.

---

## 3. Merge of `final-gap-resolution` into `main` (commit `b40cb62`)

The user chose a **full merge** (bring everything from `final-gap-resolution`
into `main`, including its own older files), rather than a merge limited to
just the active `src/xids` system.

- **1,500 files changed, 825,637 insertions(+), 6,644 deletions(-)**
- 3 real conflicts, all `CONFLICT (modify/delete)`: `configs/track_b_features.yaml`,
  `src/data/track_b_loader.py`, `src/defense/constraints.py` — deleted on
  `main`, modified on `final-gap-resolution`. Resolved by keeping the
  `final-gap-resolution` versions (consistent with "full merge").
- Pushed to `origin/main`.

### Bug hit and fixed during the merge

Switching branches on Windows (`core.autocrlf=true`) rewrote two **locked**
config files (`configs/xids.yaml`, `configs/xids_gaps.yaml`) from LF to CRLF
line endings on disk. This broke their SHA-256 integrity checks, even though
the committed content in git was never touched — it was a working-tree-only
encoding artifact.

Fixed by re-extracting the exact committed bytes with `git show HEAD:<path> > <path>`
on both branches. Verified both files' hashes now match their lock files
exactly, with zero real content difference (`git diff` showed nothing).

---

## 4. Full verification results (after the merge)

### Tests
- **355 tests collected** repo-wide — zero import/collection errors.
- `tests/xids/` (the active system, gaps, adaptation, G3/G6 fixes): **53 / 53 passed**.
- Rest of the repo: **292 passed, 12 skipped, 0 failed**.
- API endpoint tests specifically: **15 / 15 passed**.

### Locked-file integrity
All 3 lock files checked, 49 locked outputs total, **0 mismatches**:
- `results/xids/lock.json` — 21 files, all match
- `results/xids/gaps/lock.json` — 25 files, all match
- `results/xids/fewshot/lock.json` — 3 files, all match

### Syntax / imports
- 17 old scripts flagged a false-positive "syntax error" from a BOM marker at
  the top of the file (a plain-Python `ast.parse` artifact). Confirmed with
  `py_compile` that all of them compile fine — not real errors.
- All active `src/xids` modules (`data`, `features`, `models`, `drift`,
  `explain`, `risk`, `api`) import cleanly.

### Dashboard / API (manually run and checked in-browser)
Started the `qacs-ids` server (`python -m src.xids.api`, port 8017) and loaded:
- **Overview** — dataset stats and best scores render correctly.
- **Research gaps** — all G1–G11 tables load with current data.
- **Datasets** — cleaning record table loads correctly.

No real console errors (only stale 503s left over from a page loaded before a
server restart).

---

## 5. Current research gap status (G1–G11)

**As first defined: 4 filled, 3 partly filled, 4 not filled.**
**By claim scope: 9 of 11 addressed** (4 as first defined, 4 narrower, 1 weak pass). G1 and G8 are open.
The scientific class is 4 verified, 3 partially verified, 4 unsupported.
The last column is the completion study: revised claims, fixed first and tested once on flows the final study never scored.
Three of seven are met. They do not replace the original results.

| Gap | As first defined | By claim scope | Scientific class | Summary | Revised claim |
|---|---|---|---|---|---|
| G1 Cross-dataset | Not filled | Open | Unsupported | No variant (v1 to v6) passes with 100 labels. | Not met: 11 of 12 runs (one at 5.11% false alarms) |
| G2 Risk fusion | Not filled | Filled, narrower claim | Unsupported for the original mark | On 5G-NIDD with 500 target labels the fusion beats the source-chosen signal in 10 and 12 of 12 runs. The original mark is still not met. | **Met** on 5G-NIDD, network only (completion study: not met, 30 of 48) |
| G3 Abstention | Filled | Filled | Verified | 10 of 12 within-dataset runs accepted, none breaks a limit. | – |
| G4 Sensor errors | Filled | Filled | Verified | Holds for the joint-loss network only. | – |
| G5 Explanations | Not filled | Filled, narrower claim | Unsupported | Explanation strength meets 9 of 24 limits. Entropy finds wrong decisions better. | **Met** with entropy, within a dataset |
| G6 Explanation cost | Partly filled | Filled, narrower claim | Partially verified | Works within a dataset in nearly all runs, not across datasets. | **Met** within a dataset, 24 of 24 runs |
| G7 Leakage | Filled | Filled | Verified | No shared flow group, all hashes match. Copies that differ only in duration remain. | – |
| G8 Features | Partly filled | Open | Partially verified | Units match. The feature choice used labels of both datasets. | Not met: 9 of 12 runs |
| G9 Robustness | Filled | Filled | Verified | 88.4% (CIC) and 80.6% (UNSW) of attacks kept after the strongest attack. Within a dataset only. | – |
| G10 Drift | Partly filled | Weak pass | Partially verified | The mark was written after the results, then missed when it was fixed first. | Not met: 3 of 4 cases |
| G11 Joint loss | Not filled | Filled, narrower claim | Unsupported | Meets 3 of 4 limits. Loses 0.129 macro-F1 from UNSW to CIC. | **Met** with 500 target labels; most of the gain is from the labels |

**5G-NIDD test (one time, protocol locked first).** G2 passed on both test sets (14,150 and 192,906 flows; mean AURC difference
-0.079 and -0.114, intervals below zero). G1 and G8 passed 0 of 12 runs and keep their statuses. Limits of the G2 claim: the fusion
uses 500 labelled 5G-NIDD flows, only the network model was tested, the detector itself is poor on this network, and flows were
rebuilt from records by an inferred rule. See the
[report](results/final_gap_campaign/nidd_score_20261225/FINAL_SCIENTIFIC_REPORT.md). The 5G-NIDD labels are now used.

**IoT-23 and ToN-IoT tests (27 December, one time each, locked first).** No status changed. IoT-23 tested G1, G5, G6, G8, G10 and
G11; only G10 met its mark, and never retraining met it too. ToN-IoT tested G6, G8 and G10; none passed (G6 missed in one of 12
checks). An earlier project phase had used ToN-IoT, so it was not new to the project. The table of all three external tests is in
[RESEARCH_GAPS.md](RESEARCH_GAPS.md). The IoT-23 and ToN-IoT labels are now used.

**New-network test of G5 and G6 (27 December, one time, locked first).** Using 1,000 labelled flows of the new network, drawn from CIC and UNSW themselves, G5 met its limits in 14 of 24 runs and G6 in 16 of 24. Both are not met, and status is unchanged. The report is [results/g5_g6_v2/report.md](results/g5_g6_v2/report.md).

**G1 and G8 with five source networks (27 December, plan approved first).** Neither met its limits on any of the four external
networks (three were needed), so the final 12 runs on CIC and UNSW were not made. G1 mean recall was 0.20 to 0.76 (0.80 needed),
and the chosen features lowered macro-F1 on every network. Both stay open. The four networks can no longer be independent tests.
See the [report](results/g1g8_v2/c2/REPORT.md).

**G1 and G8 with richer inputs (27 December, plan approved first).** Eight more inputs (packet sizes and timing spread) were added to the 13.
On HIKARI-2021, G1 recall was 0.231 (0.80 needed) and the chosen inputs changed macro-F1 by -0.005 (more than +0.01 needed). Both missed, so
the final 12 runs were not made. Both stay open. See the [report](results/g1g8_v2/c3/REPORT.md).

**G1 with more labels and traffic history (28 and 29 December, each locked first).** Three short studies on networks used before. The
threshold was set on the scored flows, so recall is an upper limit. G1 and G8 stay open.
- 13 inputs, up to 40,000 labels: recall 0.700 on 5G-NIDD and 0.495 on HIKARI-2021 (0.75 needed), so it stopped. [Report](advanced_g1_g8/results/REPORT.md).
- 12 more inputs that count recent traffic: IoT-23 reached 0.876, but 5G-NIDD only 0.462 (0.80 needed), so it stopped. [Report](context_g1_g8/results/REPORT.md).
- 2,000 labels with these counts: the mark was met on ToN-IoT, IoT-23 and 5G-NIDD, but only as a weak pass. On ToN-IoT, remembering which
  hosts attacked works as well, and 2 of 6 runs on IoT-23 stayed below 0.80. Spread labels were no better than random ones. [Report](label_choice_g1/results/REPORT.md).

**G1 with labels in time order (29 December, one run, locked first).** On CIC and UNSW with up to 2,000 labels, **1 of 12 runs passed** (all 12
needed). Recall was at least 0.989 in every run, but false alarms were 0.064 to 0.078 on CIC and 0.023 to 0.065 on UNSW (0.05 allowed). G1
stays open; G8 was not tested here. The reserved network (InSDN) was not opened. See the [report](time_order_g1/results/REPORT.md).

**HIKARI-2021 test (27 December, one time, locked first).** Easier marks for G1 and G8, chosen after seeing earlier results. Both were
missed: G1 mean recall 0.19-0.20 (needed 0.80); G8 gain 0.001-0.008 with 5-6 of 12 runs better (needed 0.01 and 9). The
[report](results/final_gap_campaign/hikari_score_20261227/FINAL_SCIENTIFIC_REPORT.md) has the limits. The labels are now used.

**Status by scope:** 9 of 11 addressed. As first defined: G3, G4, G7, G9. Narrower claims: G2, G5, G6, G11. Weak pass: G10
(never retraining passes too). Open: G1, G8.

**Exploratory follow-up for G1, G2, G8 and G10:** new methods met the development target for G1, G8 and G10 and missed it for G2.
It changed no status, because no untouched CIC or UNSW data was left. The passes also have clear limits: near-copies help G1, a fixed
schedule matches G10, and the G8 detector is not usable. See the
[report](results/xids/recovery_v1/reports/FINAL_IMPLEMENTATION_REPORT.md).

**Model backups in `results/xids/`:** `backup_before_g11_2026-12-24` and `backup_v3_before_final_2026-12-25` match the lock
file. `backup_before_retrain_2026-12-24` was copied while a training run was replacing files, so it mixes retrained and
original models. Do not restore from it.

---

## 6. Where to read more

- [FINAL_RESEARCH_REPORT.md](FINAL_RESEARCH_REPORT.md): start here.
- [FINAL_ROOT_CAUSE_ANALYSIS.md](FINAL_ROOT_CAUSE_ANALYSIS.md): why G5 and G11 failed.
- [FINAL_SCIENTIFIC_AUDIT.md](FINAL_SCIENTIFIC_AUDIT.md): all gaps, corrections and threats to validity.
- [docs/PAPER_IEEE_PROVISIONAL.pdf](docs/PAPER_IEEE_PROVISIONAL.pdf): provisional paper, not ready for submission.

**Tests:** 83 passed in `tests/xids` on 25 December 2026. All 267 locked files match their hashes.

# QACS-IDS — Project Status

_Last updated: 2026-12-24_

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
- `tests/xids/` (the active system, gaps, adaptation, G3/G6 fixes): **51 / 51 passed**.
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

| Gap | Status | Summary |
|---|---|---|
| G1 | Not filled | Cross-dataset generalization. Zero-shot catches at most 15.5% of attacks across datasets. With 100 labels, adaptation helps (macro-F1 0.783–0.836) but doesn't meet the strict pass mark. |
| G2 | Not filled | Risk fusion reliability. Fused score clearly better in 9/24 runs, clearly worse in 15/24. |
| G3 | **Filled** | Selective prediction. With a stricter internal target (7% instead of 10%), all accepted within-dataset runs now stay within limits. |
| G4 | Filled | Measurement robustness. All within-dataset models stay within limits under timing/packet-loss error. |
| G5 | Partly filled | SHAP reliability. Passes additivity/deletion/random-label checks; explanation strength doesn't reveal wrong decisions. |
| G6 | Partly filled | Computational efficiency. A one-signal risk score now passes 15/24 runs (up from 3/24), all 12 within-dataset runs pass; cross-dataset still mostly fails. |
| G7 | Filled | Data leakage prevention. No shared flow groups, all hashes match, 192/192 scores recomputed. |
| G8 | Partly filled | Feature compatibility. Units/definitions match, but 8 of 13 features point opposite directions across datasets. |
| G9 | Partly filled | Black-box adversarial robustness. Full network keeps 79.3% catch rate on CIC, 26.1% on UNSW after strong attacks. |
| G10 | Partly filled | Concept drift resilience. Retraining raises CIC macro-F1 from 0.856 to 0.941 on later days; UNSW shows little drift. |
| G11 | Partly filled | Robust optimization. Joint loss improves robustness/stability but costs 0.7–1.9 macro-F1 points. |

---

## 6. Bottom line

- `main` and `final-gap-resolution` are both clean, tested, and fully pushed.
- Nothing is broken by the cleanup or the merge.
- The project's "clean code with updated system architecture" goal is met on
  `main`: the old three-dataset pipeline is gone, and the active two-dataset
  `src/xids` system (with G1–G11) is the one in place and verified working.

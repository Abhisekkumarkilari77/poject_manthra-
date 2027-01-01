# Phase 3 result: robustness and transfer

Run on 2 January 2027, after lock 3. Labels in time order, scored on the **selection part** of CIC and UNSW, three seeds. No report flow was scored.

**In short:** the final model is **R2 with the robust training** (sensor errors and attack copies while it trains). On clean flows it scores about the same as plain R2. **Whether it resists sensor errors or attacks better is not measured yet**, and no gap has a verdict.

## The choice (mean of 3 seeds)

The rule, fixed before the run: the robust variant wins if its macro-F1 is no more than 0.01 below plain R2 in all four settings.

| Setting | Plain R2 macro-F1 | Robust macro-F1 | Robust minus plain | Robust recall / false alarms |
|---|---|---|---|---|
| CIC | 0.726 | 0.724 | -0.002 | 0.387 / 0.022 |
| UNSW | 0.872 | 0.873 | +0.000 | 0.973 / 0.023 |
| CIC→UNSW | 0.868 | 0.865 | -0.003 | 0.968 / 0.024 |
| UNSW→CIC | 0.939 | 0.942 | +0.003 | 0.941 / 0.029 |

The largest loss is 0.003, so the robust variant is the final model.

## What was built for the four gaps

The code runs on made-up labels and is tested. It gives its first real numbers in phase 4.

| Gap | What is ready |
|---|---|
| G4 | share of alarms that change, and macro-F1 lost, when 1% or 5% of packets are lost and durations are off by up to 5% |
| G8 | columns that separate attack from normal the same way in source rows and labels, against all columns |
| G9 | recall before and after a search for a valid change of the flow that hides an attack |
| G11 | plain, joint-loss and control networks from the same start |

## Things that will matter in phase 4

- **CIC still stops at 39% recall**, with no threshold in 10 of 16 batches, for both variants. G9 needs 70% recall after an attack, so on CIC with time-ordered labels it cannot pass.
- **G8 on UNSW→CIC:** no column can be chosen until the labels include an attack, and CIC's first day has none. Those batches count against G8.
- **Cost:** one robust run took 125 to 816 seconds, against 23 to 76 for plain R2 (three at a time). The final model alone, four settings and six seeds, is about 1 hour 15 minutes. The rest of phase 4 has not been timed.

## Checks

- Plain R2 reproduced its phase 2 macro-F1 exactly in all 12 runs.
- Locks 1 to 3 hold. No file outside `2000_label/` changed since before phase 1 (8,804 files compared).
- 171 tests passed before the lock.
- The run took 41 minutes.

The numbers are in `final_model.json`; the choices made while building are in `PHASE3_LOG.md`.

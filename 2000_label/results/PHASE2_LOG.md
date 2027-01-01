# Phase 2 log

Built on 1 January 2027, test-first.

## Choices made while building, before lock 2

`PLAN.md` is locked since phase 1, so these are recorded here.

| Choice | Why | Cost if wrong |
|---|---|---|
| Source rows of a cross-network run are drawn **outside** the source network's report part | the plan drew them from the whole network, so report labels would have helped to pick the recipe | source rows come from 40% of CIC or UNSW, not all of it |
| Training functions take rows that carry the flow values and counts, not bare `x, y, w` | phase 3 needs them for sensor errors and attacks | none |
| "Pseudo-labels weigh 0.3 of the real labels" = 0.3 of all real training rows, source included | the plan's wording allows either | pseudo-labels weigh more in cross runs than under the other reading |
| No self-training when the training rows hold one class | such a model can only label one class | none |
| `run_steps` takes several recipes at once, and R5 reuses the fits of R1 and R4 | less computing, same result | none |
| A source network's report labels are blanked before its source rows are drawn | same rule as the first row | none |

## Rehearsal on made-up labels (`run.py trial 2`)

- All runs finished: five recipes in four settings, plus the whole-period and no-label arms, 5G-NIDD in time order and HIKARI, which later phases use.
- Largest gap between recall and false-alarm rate: 0.001 (expected at most 0.03).
- The time estimate for phases 2 to 5 was 46 hours, against 18 hours in phase 1. The same timing test ran 2.5 times slower this time.

## The run on real labels

- `run.py choose` finished once, without a restart: 12 recipe runs and 24 label-curve runs, in 56 minutes.
- Winner: R2. Results and their limits are in `PHASE2_REPORT.md`.
- CIC within a network has no threshold in 10 of 16 batches (seed 11 traced batch by batch). Not changed: the rule was fixed before the run.
- Locks 1 and 2 still hold.

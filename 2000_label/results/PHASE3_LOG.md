# Phase 3 log

Built on 2 January 2027, test-first.

## Choices made while building, before lock 3

`PLAN.md` is locked since phase 1, so these are recorded here.

| Choice | Why | Cost if wrong |
|---|---|---|
| The G4 and G9 measurements take a list of (detector, rows) pairs, one per batch, not a single detector | the plan says each flow is scored by the detector that was current when its batch began | none |
| In the robust variant the sensor error of an odd epoch is applied on top of that epoch's attack copies | the plan asks for both and does not give an order | attack copies are seen exactly only in even epochs |
| Only the network form of the robust variant is built | phase 2 chose a network, so the forest and mixed forms would never run | none |
| The `forest` detector of phases 4 and 5 stays the plain forest of recipe R1 | it is the comparator | G4 is judged for an unhardened forest |
| G11 environments within a network are four slices in time of whatever rows a model trains on | a held-out fit trains on a subset of the labels | its slices are narrower than the final model's |
| G8 keeps no column while the source rows or the labels hold one class only, and that batch's chosen forest raises no alarm | "at least 0.10 from 0.5" cannot be met when it cannot be computed | in UNSW to CIC the first batches count against G8, because CIC's first day has no attacks |
| The final-model rule compares the mean macro-F1 over seeds 11, 22, 42 in each setting, arm T, with the 0.01 limit of the G9 mark | same seeds and part as the recipe choice | none |
| The plain recipe is fitted again here and not copied from phase 2 | both variants then go through the same code | a few minutes of computing |

## Rehearsal on made-up labels (`run.py trial 3`)

- All runs finished: both variants in the four settings (one seed), the robust variant on HIKARI with whole-period labels, and G4, G9, G11 (within CIC and CIC to UNSW) and G8 (CIC to UNSW).
- Largest gap between recall and false-alarm rate: 0.002 (expected at most 0.03). G8 kept no column, as it should with random labels.
- One seed of the four settings took 18.5 minutes with 3 workers. The robust variant takes about 8 to 15 times as long to train as the plain one.
- One test was added after the rehearsal: the joint loss changes the model when its weight is 0.3. All 171 tests pass.

## The run on real labels

- `run.py robust` finished once, without a restart: 12 runs in 41 minutes.
- Final model: R2, robust variant. Results and their limits are in `PHASE3_REPORT.md`.
- Plain R2 reproduced its phase 2 scores exactly. Locks 1 to 3 hold.

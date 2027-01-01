# Phase 1 log

Built on 1 January 2027, test-first. No real label was read: every split and trial used made-up labels.

## Changes to the plan, made before the lock

| Change | Why | Cost if wrong |
|---|---|---|
| The stream is ordered by the minute a flow **ended**, not started | the saved tables hold the end minute, and a flow can only be scored once it ends | order differs from `time_order_g1`, so the two are not directly comparable |
| The list of project files (`project_before.json`) stays in `data/` | it names every file on this computer and the repository is public | none |
| The lock also covers the project files the study imports | a change there would change the results | an unrelated edit to one of them stops the study |
| A test that expected the wrong message was corrected | the first missing lock is lock 1 | none |

## Found, not changed

- **5G-NIDD in time order reads 799 labels at most** (7 batches, first one 127). Many flows share a minute. Every other timed network gets 16 batches and 1,880 labels.
- The real label files are first read in phase 2. Their joins are tested on small made-up arrays only; nidd and toniot also check that the flow values match.
- CIC and UNSW ask 1,880 of the 2,000 labels before the last batch.

## Checked before the lock

- 93 tests pass (`py -3.11 -m pytest 2000_label/checks -q -p no:cacheprovider`).
- Review found and fixed two crashes that later phases would have hit: asking HIKARI for labels in time order, and judging a run that could not be tested.
- The label files have the right shape for every table, and the flow values of nidd and toniot match. No label value was read for this.
- The review was by the author only; no second reviewer.

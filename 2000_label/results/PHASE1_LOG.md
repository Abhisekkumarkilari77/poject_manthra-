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

- The real label files are first read in phase 2. Their joins are tested on small made-up arrays only; nidd and toniot also check that the flow values match.

## Checked before the lock

- 93 tests pass (`py -3.11 -m pytest 2000_label/checks -q -p no:cacheprovider`).
- Review found and fixed two crashes that later phases would have hit: asking HIKARI for labels in time order, and judging a run that could not be tested.
- The label files have the right shape for every table, and the flow values of nidd and toniot match. No label value was read for this.
- The review was by the author only; no second reviewer.

## Label rule changed after the first lock

Asked for by the user on 1 January 2027, before any real label was read and before any result existed. The first lock is kept as `lock_1_first.json`.

**Before:** every batch asked for 112 more labels. 5G-NIDD has only 7 batches, so it stopped at 799 of 2,000.

**Now:** what is left of the budget is spread over the batches that can still use a new label. The last batch of every timed network sees 2,000 labels (the other four saw 1,880 before, and now ask 120 a batch). The setting `batch` is gone.

**What stays on 5G-NIDD** (made-up labels, seed 11):

| Batch | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| Labels | 127 | 127 | 752 | 1,064 | 1,376 | 1,688 | 2,000 |
| Share of report flows | 25% | 9% | 6% | 29% | 9% | 7% | 1% |

So 34% of its report flows are scored with 127 labels. Only 127 lane flows had finished an hour before scoring began, and batch 1 starts six minutes after batch 0, too soon for a new label to arrive.

94 tests pass with the new rule.


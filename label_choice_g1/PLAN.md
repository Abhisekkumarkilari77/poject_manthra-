# Plan: better label selection for G1, one phase

Status: **APPROVED by the user on 29 December 2026.** Development evidence only: all three networks were used before.

## 1. Question

Can 2,000 well-spread labels reach recall 0.80 at 5% false alarms on 5G-NIDD, IoT-23 and ToN-IoT?

## 2. The approved plan

1. Lock the rules, code and pass mark before any training.
2. Split each network's traffic blocks (one sender, ten minutes) into two halves without looking at labels. One half is for labelling, the
   other only for scoring. No copies are shared, and there is a 5-minute gap between them.
3. Choose 2,000 flows from the labelling half in two ways:
   - **Random:** plain random choice, for comparison.
   - **Spread:** group similar flows, then take a few from each group, host and time. Labels are revealed only after the choice.
4. Train the same two models (random forest and LightGBM) with six seeds, using the old and new inputs.
5. Report recall for each network, seed and attack type, plus new attackers and the "remember the hosts" rule.

**Pass mark**
- Average recall with *spread* must be at least **0.80 on all three networks**.
- A run with no attack labels counts as 0.
- If any network fails, the study stops, with no second version.

## 3. Details the plan left open, fixed before any training

| Point | Rule |
|---|---|
| Halves | Half of the blocks, in random order by hash and seed. Halves hold equal numbers of blocks, not of flows |
| Gap and copies | A scoring flow is dropped if its sender has a labelling block within 5 minutes, or if a copy of it is in the labelling half. Both ways of choosing are scored on the same flows |
| Spread | 400 groups by k-means on the 25 standardised inputs of the labelling half. Labels are dealt out in rounds: one per group in each round; within a group, hosts take turns; within a host, its ten-minute blocks take turns |
| Inputs | *old*: 13. *plain*: 13 + 12 counts. *relative*: 13 + 12, six counts as ranks. As in `context_g1_g8` |
| Models | Same settings as in `context_g1_g8` |
| Recall | Highest recall with at most 5% false alarms on the scored flows. The threshold is set on the scored flows, so this is an **upper limit** |
| Value of a network | Best mean over six seeds among both models and the inputs *plain* and *relative*, as in `context_g1_g8`. *Old* is reported next to it |
| No attack among the scored flows | Counts as 0 |

A pass is called **weak** if any of these holds:
- no single model and input set reaches 0.80 on all three networks;
- on some network the "remember the hosts" rule comes within 0.01 of the detector;
- on some network attackers without a labelled attack are caught below 0.80.

## 4. What the result means

- **Pass:** 2,000 labels look workable on these three networks. G1 is still **not filled**: these networks were used before, the threshold is an
  upper limit, and HIKARI-2021 is unsolved. A locked final test would come next.
- **Fail:** choosing labels better is not enough. G1 and G8 are reported as open.

## 5. Limits known in advance

- The idea was chosen after `context_g1_g8` failed on 5G-NIDD (0.462), so these results cannot confirm anything on their own.
- The split differs from `context_g1_g8`, so the two sets of numbers are not directly comparable. *Random* is the fair comparison here.
- Spread needs all flows of the labelling half to be collected before labels are asked. It is not a test in time order.

Not covered: downloads, InSDN, commits, pushes, or edits to the paper, slides or gap list.

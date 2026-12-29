# G1 and G8 campaign c2: many source networks

Run on 27 December 2026 under the approved plan, `docs/G1_G8_PLAN_C2.md`.

**Early stop. Neither gap met its limit on any of the four networks. The 12 final runs on CIC-IDS2017 and UNSW-NB15
were not run, InSDN stays closed, and G1 and G8 stay open.**

## What was tested

Each of four networks took a turn as the new network. The detector learned from the five others (including
CIC-IDS2017 and UNSW-NB15) and 500 labelled flows of the new one. Three seeds, 12 turns, at most 100,000 scored flows per turn.
The method was chosen by its worst network, as the plan says: **M1**, the random forest without extra steps.

## G1: detecting attacks on a new network

To go on, 3 of 4 networks needed a mean recall of at least 0.80 and mean false alarms of at most 0.05. **0 of 4 did.**

| New network | Recall | False alarms | Both limits met | Recall without its labels | False alarms without its labels |
|---|---|---|---|---|---|
| 5G-NIDD | 0.440 | 0.040 | No | 0.075 | 0.013 |
| IoT-23 | 0.662 | 0.067 | No | 0.132 | 0.180 |
| ToN-IoT | 0.764 | 0.024 | No | 0.038 | 0.294 |
| HIKARI-2021 | 0.197 | 0.041 | No | 0.312 | 0.125 |

False alarms were within the limit on three networks. Recall was too low on all four.

All three methods, recall / false alarms:

| Method | 5G-NIDD | IoT-23 | ToN-IoT | HIKARI-2021 | Worst-network macro-F1 |
|---|---|---|---|---|---|
| M1 | 0.440 / 0.040 | 0.662 / 0.067 | 0.764 / 0.024 | 0.197 / 0.041 | 0.588 |
| M2 | 0.357 / 0.029 | 0.700 / 0.067 | 0.835 / 0.027 | 0.270 / 0.042 | 0.531 |
| M3 | 0.351 / 0.033 | 0.727 / 0.085 | 0.806 / 0.014 | 0.260 / 0.041 | 0.524 |

Choosing another method would not have changed the stop: M2 and M3 meet both limits on ToN-IoT only.

## G8: features that keep their direction

To go on, 3 of 4 networks needed a mean macro-F1 gain above 0.01 over all 13 features. **0 of 4 did.**

| New network | All 13 features | Chosen features | Gain | Above 0.01 |
|---|---|---|---|---|
| 5G-NIDD | 0.588 | 0.469 | -0.118 | No |
| IoT-23 | 0.744 | 0.689 | -0.056 | No |
| ToN-IoT | 0.657 | 0.551 | -0.106 | No |
| HIKARI-2021 | 0.591 | 0.573 | -0.018 | No |

The chosen features were worse on every network, and with all three methods. The rule kept 4 to 7 of the 13 features.

## What this shows

- More source networks did not solve either gap with these methods and features.
- The 500 labels of the new network raised macro-F1 on every network, but not enough.
- Dropping features lowered macro-F1, as it mostly did in campaign c1.

Why recall stayed low was not tested. The 13 features holding too little information about some attacks is a possible reason.

## Limits

- The labelled flows here were random, not in time order. That is the easier setting, and it still missed the limits.
- One random-forest recipe and one feature rule. Other methods were not tried.
- There was no run with one source network under the same settings, so this does not measure how much the extra networks helped.
- HIKARI-2021 labels say only attack or normal, so there is no result by attack type.
- The comparisons planned for step 6 (labels alone, random feature sets, without near copies) were not reached.
- 5G-NIDD, IoT-23, ToN-IoT and HIKARI-2021 were used for training and method choice here. They can no longer
  serve as independent tests. Their earlier one-time results are unchanged.

## Changes during the work

All of these came before any turn had finished, and no pass mark or method was changed.
- UNSW's 40,000 training rows held too few attacks, so CIC and UNSW gave flows from all their open groups.
- A first run was stopped because memory ran low. The workers then shared one copy of the data.

## Files

`choose.csv` (all results), `choice.json` (the decision), `code_before_choose.sha256` (code hashes, unchanged after the run),
code and tests in `research/g1_g8_c2/`. The `data/` folder is large and must not be committed.

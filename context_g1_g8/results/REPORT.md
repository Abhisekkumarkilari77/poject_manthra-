# Traffic-context study: stopped at step 2

28 December 2026. Plan: `../PLAN.md`. Settings: `../settings.json`. Numbers: `step2/*.json`. **G1 and G8 stay open. InSDN was not opened.**

## Question
Do 12 new inputs, which count what a flow's sender, receiver and pair did in the last minutes, make recall 0.80 at 5% false alarms
reachable on IoT-23, ToN-IoT and 5G-NIDD? The rule fixed before the run: all three must reach it, or the study stops.

## Result
Mean of six seeds, up to 40,000 labelled flows, best of the views and models that the rule allows. Recall is an upper limit, because the
threshold is chosen on the scored flows.

| Network | 13 old inputs (best model) | With the new inputs | Needed | Reached |
|---|---|---|---|---|
| ToN-IoT | 0.995 | 0.995 | 0.80 | yes |
| IoT-23 | 0.691 | 0.876 | 0.80 | yes |
| 5G-NIDD | 0.278 | **0.462** | 0.80 | **no** |

HIKARI was left out because its records have no start times. It counts as **not solved**.

All three networks carry the "weak" mark:
- **ToN-IoT:** a rule that only remembers which hosts attacked reaches 1.000, as good as the detector. Attackers not seen in the labels are
  caught at 0.319 (few flows: 6 to 114 per seed).
- **IoT-23:** new attackers 0.784, below 0.80 (7 to 6,918 flows per seed). The host rule reaches 0.572, so hosts alone do not explain the gain.
- **5G-NIDD:** new attackers 0.460. The host rule reaches 0.002.

## What went wrong on 5G-NIDD
- Recall by seed ranges from 0.000 to 1.000 (relative form, forest: 0.000, 0.000, 0.439, 1.000, 0.452, 0.880).
- The network has few, very large blocks of traffic (one sender, ten minutes: up to 49,819 flows). A seed's labels therefore show only
  some attack types: seed 11 had two of seven, seed 42 one of seven.
- By type: UDPFlood 0.310, SYNFlood 0.215, SlowrateDoS 0.480, HTTPFlood 0.710.
- That the missing types cause the failure fits these numbers but was not tested separately.

## The run without attack labels
Seed 22 had no attack among its labels and counts as 0 (see `DEVIATIONS.md`). Without it the mean is 0.554, still far below 0.80, so it does
not change the decision.

## What improved
- IoT-23 with the new inputs, forest, all seeds pooled: Okiru 0.263 to 0.919, C&C 0.543 to 0.998, HeartBeat 0.308 to 0.998. DDoS stays low, 0.392.
- The new inputs alone reached 0.968 on IoT-23. That view was for information only and was not part of the rule.
- Not everything improved: ToN-IoT mitm fell from 0.778 to 0.121 (428 flows).

## Limits
- Labelled and scored flows were kept apart by host and time, which is stricter than in `advanced_g1_g8`. Its numbers (for example 5G-NIDD
  0.700 with the old inputs) are **not** comparable with the ones here.
- The three networks were used in earlier studies of this project, so this is development evidence, not an untouched test.
- IoT-23 uses at most the first 10 million flows of each capture.

## Checks
- Step 1: all five tables passed. Every flow used had a time and both addresses; the old inputs equal the existing tables; about 2,000 flows
  per network recounted slowly, largest difference below 0.000001.
- 11 code checks passed, and the dataset freeze test passed. After the lock no locked file was changed.
- Three mistakes were found and fixed before the lock: short history in time slices, number type in ToN-IoT, and too few labels on 5G-NIDD.
- Comparison with the rest of the project: 8,579 files before and after, 0 different.

Steps 3 to 6 were not run, as the rule says.

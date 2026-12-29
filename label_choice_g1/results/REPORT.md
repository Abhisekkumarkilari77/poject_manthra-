# Label choice study: pass mark met, but only a weak pass

29 December 2026. Plan: `../PLAN.md`. Numbers: `verdict.json`, `runs_*.json`, `explain_*.json`.
**G1 and G8 stay open. HIKARI-2021 counts as not solved. InSDN was not opened.**

## Question
Can 2,000 well-spread labels reach recall 0.80 at 5% false alarms on 5G-NIDD, IoT-23 and ToN-IoT? All three were needed.

## Result
Mean of six seeds, 2,000 labels. Recall is an upper limit, because the threshold is set on the scored flows.

| Network | Spread | Random, same detector | Spread, 13 old inputs | Seeds at 0.80 or more (spread) | "Remember the hosts" rule | New attackers |
|---|---|---|---|---|---|---|
| ToN-IoT | 0.994 | 0.988 | 0.986 | 6 of 6 | **1.000** | **0.287** (2 to 120 flows per seed) |
| IoT-23 | 0.835 | 0.835 | 0.584 | **4 of 6** | 0.559 | 0.832 (1 to 10 flows in five of six seeds) |
| 5G-NIDD | 0.999 | 0.999 | 0.825 | 6 of 6 | 0.007 | 0.999 |

- **The pass mark is met.** One detector (forest, plain inputs) reaches it on all three networks: 0.990, 0.835 and 0.999.
- **It is a weak pass** by the rule fixed in advance: on ToN-IoT, remembering which hosts attacked works as well as the detector, and attackers
  without a labelled attack are mostly missed.

## The idea itself did not help
Spread labels were not better than random ones: a change of 0.000 on 5G-NIDD, 0.000 on IoT-23 and +0.005 on ToN-IoT.
Random labels meet the same mark. So this study does **not** show that choosing labels better solves the problem.

What did help were the 12 counts of `context_g1_g8`: IoT-23 0.584 to 0.835 and 5G-NIDD 0.825 to 0.999 (spread labels).

## Why 5G-NIDD rose from 0.462 to 0.999
Checked after the result with `code/explain.py`. It decides nothing.

- **Labels now cover more of the recording.** In `context_g1_g8`, 40,000 labels came from random blocks until the budget was full. One block can hold
  49,819 flows, so the labels held only 0 to 6 attack blocks per seed. Here half of all blocks may be labelled, and 2,000 labels held 6 to 13 (random)
  or 9 to 13 (spread) attack blocks. In that study, seeds with more attack blocks mostly had higher
  recall (0 to 2 blocks: 0.00 to 0.44, 5 to 6 blocks: 0.88 to 1.00). This fits, but was not tested on its own.
- **It is not the same attack seen from another sender.** Almost all scored attacks have no labelled attack in the same recording within
  10 minutes, and these were caught at 0.99 or more in every seed.
- **It is still the same lab and the same attack tools.** That can make the task easier than a truly new network.

## What still fails
- **IoT-23 DDoS: 0.220** over all seeds. Seeds 22 and 202, whose scored half holds most of it, reach only 0.605 and 0.523. The rule for G1 asks for 0.80
  in **every** run, so IoT-23 would not pass it.
- ToN-IoT: mitm 0.524, ransomware 0.494 (few flows). 5G-NIDD: UDP scan 0.258 (186 flows).

## Limits
- **Not in time order.** Labels come from the whole period, also from after the scored flows. In study c1, labels from the whole
  period, picked evenly by true label, passed 11 of 12 runs. Labels in time order passed at most 6 of 12. This result does not remove that problem.
- The threshold is an upper limit. In use it must be set from the labels alone.
- Few normal flows were scored on 5G-NIDD (2,412 to 5,057 per seed), so its false alarm rate is less certain.
- The split differs from `context_g1_g8`, so 0.462 and 0.999 are not a fair before-and-after comparison.
- The three networks were used before and the idea was chosen after a failure on one of them. This is development evidence.

## Checks
- Rules, code, data and pass mark were locked at 00:12, before any training. Choices were saved before any label file was opened.
- 9 code tests passed before the lock. A trial with made-up labels gave recall about 0.05, as chance should.
- The verdict was recounted from the raw runs, and refitting the winning detector repeated every recall exactly.
- 8,613 project files outside this folder: same size and change time before and after.
- `code/explain.py` was written after the lock and after the result. No locked file was changed.

As the plan says, there is no second version of this study.

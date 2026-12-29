# G1 and G8 campaign c3: richer inputs

Run on 27 December 2026 under the approved plan, `docs/G1_G8_PLAN_C3.md`.

**Early stop. G1 and G8 both missed their limits on HIKARI-2021. The 12 final runs on CIC-IDS2017 and UNSW-NB15 were not
run, InSDN stays closed, and G1 and G8 stay open.**

## Result

New network: HIKARI-2021. Sources: CIC-IDS2017 and UNSW-NB15. Three seeds, 500 random labels, 100,000 scored flows.
The plan's rule chose **R2** (random forest plus a score for unusual traffic): mean macro-F1 0.615 against 0.608 for R1.

| Gap | Needed | Got | Met |
|---|---|---|---|
| G1 | recall at least 0.80, false alarms at most 0.05 | recall 0.231, false alarms 0.036 | No |
| G8 | macro-F1 gain above 0.01 | -0.005 | No |

R2 with all inputs, by seed:

| Seed | Attacks among the 500 labels | Recall | False alarms | Macro-F1 |
|---|---|---|---|---|
| 11 | 49 | 0.167 | 0.026 | 0.590 |
| 22 | 36 | 0.268 | 0.038 | 0.634 |
| 42 | 52 | 0.257 | 0.043 | 0.622 |

All settings (means of three seeds):

| Method | Inputs | Training | Recall | False alarms | Macro-F1 |
|---|---|---|---|---|---|
| R2 | All 21 inputs | sources + 500 labels | 0.231 | 0.036 | 0.615 |
| R2 | All 21 inputs | 500 labels alone | 0.255 | 0.037 | 0.624 |
| R2 | All 21 inputs | sources, no labels | 0.145 | 0.133 | 0.502 |
| R2 | Chosen inputs (8) | sources + 500 labels | 0.217 | 0.034 | 0.610 |
| R2 | Chosen inputs (8) | 500 labels alone | 0.296 | 0.044 | 0.639 |
| R2 | Chosen inputs (8) | sources, no labels | 0.097 | 0.084 | 0.506 |
| R2 | Old 13 inputs | sources + 500 labels | 0.244 | 0.038 | 0.619 |
| R2 | Old 13 inputs | 500 labels alone | 0.273 | 0.040 | 0.626 |
| R2 | Old 13 inputs | sources, no labels | 0.243 | 0.120 | 0.530 |
| R1 | All 21 inputs | sources + 500 labels | 0.213 | 0.033 | 0.608 |
| R1 | All 21 inputs | 500 labels alone | 0.271 | 0.039 | 0.631 |
| R1 | All 21 inputs | sources, no labels | 0.163 | 0.142 | 0.504 |
| R1 | Chosen inputs (8) | sources + 500 labels | 0.213 | 0.033 | 0.610 |
| R1 | Chosen inputs (8) | 500 labels alone | 0.336 | 0.052 | 0.648 |
| R1 | Chosen inputs (8) | sources, no labels | 0.052 | 0.077 | 0.486 |
| R1 | Old 13 inputs | sources + 500 labels | 0.225 | 0.038 | 0.609 |
| R1 | Old 13 inputs | 500 labels alone | 0.269 | 0.039 | 0.627 |
| R1 | Old 13 inputs | sources, no labels | 0.620 | 0.219 | 0.587 |

The highest recall of any setting with sources and labels was 0.244, so choosing R1 or other inputs would not have changed the G1 stop.

## What this shows

- **The 8 added inputs did not help here.** With sources and labels, macro-F1 was about the same as with the old 13.
- **The two source networks did not help either** once 500 labels were given: the labels alone scored slightly higher.
- Choosing inputs that keep their direction gave no gain.

Three seeds on one network are too few to call these small differences real. The distance to the G1 limit is large.
Why so many HIKARI attacks are missed was not tested.

## Which inputs could be used

An input was kept only if CICFlowMeter and NFStream agreed on it (254,348 paired flows of CIC Friday, no labels read).

- **Kept (8):** `fwd_size_min`, `fwd_size_max`, `bwd_size_min`, `bwd_size_max`, `bwd_size_std`, `fwd_gap_std`, `bwd_gap_std`, `flow_gap_std`.
- **Dropped (12):** `fwd_size_std`, the mean and largest gaps, and all five flag shares. The flag counts in the CIC table do not
  match the capture for about 65% of the paired flows, except FIN, which is almost always zero in both.

So this tests a small set of richer inputs. It does not show that timing or flags carry no information.

## A correction before training, stated openly

The first agreement check kept only 4 inputs, which meant stop. Part of the cause was a coding error: UDP packet sizes used the CIC
header column, although `src/data/ip_bytes.py` sets 8 bytes because that column is wrong for UDP. Only that was corrected.
The limits stayed, no label had been read and no detector trained. The second check kept 8, exactly the minimum.

Rounding the gaps to whole milliseconds would have kept five more inputs. That was seen only after the result, so it was not used.
The first result and its code are saved as `agreement_first.json` and `data_first.py.txt`.

## Checks

- UNSW flows linked to the official table: 91.3% of 313,829 (at least 90% needed). 99.9% of the linked flows have the same packet count.
- 15 tests passed before the run. Code, settings and tables have the same hashes before and after it.
- Rows of sealed flow groups were removed before training. No dataset was downloaded.

## Limits

- One new network and three seeds. HIKARI was also the hardest network in campaign c2.
- HIKARI-2021 was made with a third flow program (zeek-flowmeter). It was not part of the agreement check.
- Only 36 to 52 of the 500 random labels were attacks.
- The flows paired for the agreement check had equal packet counts in both tools, and many were very short.
- Nothing is known about these inputs on CIC and UNSW as new networks, because the final runs were not reached.
- The comparisons planned for step 6 (random sets, near copies, attack types) were not reached.

## Files

`choose.csv`, `choice.json`, `agreement.json`, `unsw_link.json`, `diagnosis.json`; code and tests in `research/g1_g8_c3/`.
The `data/` folder is large and must not be committed.

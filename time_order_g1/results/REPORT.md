# Labels in time order on CIC and UNSW: result

Run once on 29 December 2026. Rules: `../PLAN.md`, locked before any label was opened for this study. All five networks were used before, so this is
development evidence.

## Result: the mark is not met. G1 stays open.

Arm A had to pass all 12 runs (recall >= 0.80, false alarms <= 0.05, macro-F1 above source-only). **It passed 1 of 12.**

The reason has changed. In study c1 the attacks were missed. Now they are caught, but **there are slightly too many false alarms**.

| New network | Recall, arm A (lowest to highest) | False alarms, arm A | Runs passed |
|---|---|---|---|
| CIC | 0.997 to 0.998 | **0.064 to 0.078** | 0 of 6 |
| UNSW | 0.990 to 1.000 | **0.023 to 0.065** | 1 of 6 |

InSDN stays sealed. No second version of this study will be run.

## All arms

Mean recall / mean false alarms over six seeds. Only arm A decides.

| Arm | CIC | UNSW | Runs passed |
|---|---|---|---|
| **A** 25 inputs, 4 source networks, up to 2,000 labels in time order | 0.997 / 0.071 | 0.996 / 0.056 | **1 of 12** |
| B like A, 13 old inputs | 0.406 / 0.029 | 0.926 / 0.026 | 6 of 12 |
| C like A, a quarter of the labels | 0.977 / 0.130 | 0.864 / 0.216 | 0 of 12 |
| D like A, no source networks | 0.943 / 0.052 | 0.999 / 0.026 | 7 of 12 |
| E 2,000 labels from the whole period | 0.998 / 0.029 | 1.000 / 0.034 | 12 of 12 |
| F source networks only, no labels | 0.998 / 0.806 | 0.234 / 0.904 | - |

## What we learned

1. **On these two networks, the 12 counts solve the missed attacks.** On CIC, recall rose from 0.41 (arm B) to 0.997 (arm A). On attack types nobody had labelled yet it was 0.997,
   against 0.32 in c1, which had fewer inputs, labels and sources.
2. **Time order is what breaks it.** With labels from the whole period (arm E) all 12 runs pass. The likely reason: the threshold is set on earlier
   normal traffic, and later normal traffic looks different.
3. **Source networks did harm here.** Without them (arm D), false alarms were lower in 11 of 12 runs. The price was lower recall on CIC, down to 0.788.
   Arm D was planned as a comparison, so its 7 passes do not count as a result.
4. **500 labels are not enough** for this method (arm C: 0 of 12).

## Where the false alarms come from

This part was done after the result and uses the answers.
- **They come in bursts.** On UNSW, 57% come from one stretch of 75 minutes, where normal traffic grew quickly: 5 of 6 runs raised false alarms on 39% to 46% of
  its normal flows. Arm D did not (0.2%). On CIC, about half come from two stretches, on Wednesday and Friday afternoon.
- **On CIC, 31% to 37% are replies to a running attack:** flows labelled normal, from a host back to the one attacking it within five minutes. Arm A raises an
  alarm on 97% or more of these. Leaving them out would give 0.041 to 0.056, so 3 of 6 CIC runs would still miss the mark.

## Limits

- **A pass would have been weak.** A rule that only remembers which hosts attacked, with its best threshold, reaches recall 0.98 on CIC and 1.00 on UNSW, in all
  12 runs. On CIC, 99.6% of attacks come from one sender. So the high recall says little about networks with many attackers.
- **Arm E is not a clean pass.** It uses labels from later than the flows it scores. Without near copies of labelled flows, its false alarms on UNSW are 0.067 on
  average, and none of those 6 runs stays within 5%.
- Without near copies, arm A also passes 1 of 12.
- Bots were caught less often: 0.47 on CIC while no bot had been labelled.
- The delay of one hour, the block size and the 10% lane are assumptions. HIKARI-2021 could not be tested, because its records have no times.

## Choice of the detector (step 3)

D1 was chosen over D2 on IoT-23, ToN-IoT and 5G-NIDD: both kept false alarms within 5% on 2 of 3 networks, and mean recall on removed attack types was 0.652
and 0.647, inside the margin of 0.005. On IoT-23 the recall on removed types was only 0.25, so catching unlabelled types does not work everywhere.

## Checks

- 16 tests passed before the lock and again after the runs.
- With made-up labels, recall equalled the false alarm rate, as it should.
- `code/recount.py`, written separately, recounted all 12 runs and six arms from the saved alarms and found the same numbers. It also confirmed that every label
  was asked after its flow had ended and arrived before the flows it was used for.
- One run repeated from the start gave the same alarm on all 1,099,657 flows.
- No other project file changed (8,642 compared by size and time), and the lock is intact.
- Computing took 51 minutes for the 12 runs and 9 minutes for step 3.

Tables: `python code/tables.py`. Diagnosis after the lock: `code/where.py`, `code/replies.py`.

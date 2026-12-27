# One-time external test on IoT-23 (27 December 2026)

Protocol and lock: `configs/external_iot23/`. Scored once. Nothing was changed after the lock.

## Result
One of six gaps passed its written mark (G10), and that pass does not show that drift monitoring helps.

| Gap | Result | Near copies removed (3,713 flows) | Near copies kept (156,842 flows) |
|---|---|---|---|
| G1 new network | Not confirmed | 0 of 6 runs; recall 8% to 20% | 0 of 6; recall 58% to 72% |
| G5 wrong decisions | Not confirmed | 0 of 6; AUROC 0.67 to 0.79 | 3 of 6; AUROC 0.86 to 0.90 |
| G6 explanation cost | Not confirmed | 0 of 6; 47% to 62% of errors explained | 6 of 6; 86% to 97% explained |
| G8 features | Not confirmed | 5 of 12 runs | 11 of 12 |
| G10 drift | **Passed** | all 3 conditions | all 3 conditions |
| G11 joint loss | Not confirmed | 0 of 6 | 0 of 6 |

A gap had to pass on both test sets. G6 saved 55% to 57% of the time in every run, so it failed only on coverage.

## G10: why the pass is weak
| Mean macro-F1 distance from retraining on every window | New policy | Never retraining |
|---|---|---|
| LightGBM, copies removed / kept | 0.0064 / 0.0049 | 0.0061 / 0.0058 |
| Network, copies removed / kept | 0.0052 / 0.0040 | 0.0091 / 0.0083 |

Never retraining also meets the 0.01 limit. The policy raised an alarm in 3% of windows and caught 1 of 69 useful retraining
moments (both test sets counted). The mark is met because there was little to gain from retraining on this data.

## G11
The V-REx term changed macro-F1 by -0.067 to +0.022 against the same network without it, and lost up to 0.063 on a source network.

## Limitations
- IoT-23 flows repeat heavily: 153,129 of 156,842 test flows differ from a labelled-pool flow only in duration. The strict set is small,
  and several captures contribute fewer than 50 flows to it. The large set is mostly near copies of flows that could be labelled.
- At most 20,000 flows per capture were sampled. Capture durations are often missing and count as zero.
- IoT-23 is mostly attack traffic here (about two thirds of the label pool), unlike the source networks.
- Whether IoT-23 byte counts mean the same as in the other datasets was not verified.
- IoT-23 is a third test network and 5G-NIDD was used as a source, although the study was planned on CIC and UNSW.
- The runs share test flows. Results were not recounted by separate code.

IoT-23 test labels are now used. No method may be tuned and tested on them again.

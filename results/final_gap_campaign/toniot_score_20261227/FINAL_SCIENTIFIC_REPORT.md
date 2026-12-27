# One-time external test on ToN-IoT (27 December 2026)

Protocol and lock: `configs/gap_round3/`. Scored once. Nothing was changed after the lock.

## Result
None of the three tested gaps passed its written mark. G1, G5 and G11 were not tested.

| Gap | Result | Near copies removed (21,201 flows) | Near copies kept (266,293 flows) |
|---|---|---|---|
| G6 explanation cost | Not confirmed | 5 of 6 runs; 78.2% to 93.7% of errors explained | 6 of 6; 97.4% to 99.9% |
| G8 features | Not confirmed | 10 of 12 runs | 10 of 12 |
| G10 drift | Not confirmed | macro-F1 limit missed by both models | missed by both models |

A gap had to pass on both test sets.

## G6
Time saved was 53.6% to 55.9% in every run. The one failed run (seed 101, copies removed) explained 78.2% of errors
against a limit of 80%. The adapted detector was wrong on 54% of the strict flows in that run, so explaining 45% of them could
not have covered more than about 83% of its errors.

## G8
The chosen features beat all 13 in 20 of 24 runs across both test sets. Both versions were often poor detectors: macro-F1 of the
chosen features ran from 0.11 to 0.83.

## G10
| Mean macro-F1 distance from retraining on every window | New policy | Never retraining |
|---|---|---|
| LightGBM, copies removed | 0.050 | 0.120 |
| LightGBM, copies kept | 0.050 | 0.139 |
| Network, copies removed | 0.023 | 0.030 |
| Network, copies kept | 0.021 | 0.046 |

Never retraining fails the 0.01 limit here, so this was a real test of the policy. The policy was closer to constant
retraining than never retraining on average, but not within the limit. Alarms stayed in 30% of windows.

## Limitations
- ToN-IoT was not new to the project: an earlier three-dataset phase trained and tested on it. This study had not read its labels,
  and no method here was developed on it. (Added after the test.)
- ToN-IoT comes from the same university lab as UNSW-NB15, a source in this test.
- The label pool was 91% attacks (104,277 attacks, 10,100 normal). The 500 labels held only 38 to 47 normal flows.
- 245,092 of 266,293 test flows differ from a pool flow only in duration.
- At most 20,000 flows per file were sampled.
- IoT-23 was a source after its own one-time test; 5G-NIDD likewise. The study was planned on CIC and UNSW.
- The runs share test flows. Results were not recounted by separate code.

ToN-IoT test labels are now used. No method may be tuned and tested on them again.

# One-time test on HIKARI-2021: narrower G1 and G8 claims

Run once on 2026-12-27. Protocol, code and features were locked first (`configs/narrow_hikari/lock.json`, 34 files). All 18 prediction files were unchanged afterwards. Nothing was tuned or rerun after the result.

The marks were easier than the earlier ones and were chosen after seeing earlier results. **Both claims still failed.**

| Gap | Mark | Near copies removed (54,445 flows) | Near copies kept (300,468 flows) | Result |
|---|---|---|---|---|
| G1 | mean recall >= 0.80 and mean false alarms <= 0.05 | recall 0.200, false alarms 0.031 | recall 0.188, false alarms 0.030 | Not confirmed |
| G8 | mean macro-F1 gain > 0.01 and 9 of 12 runs clearly better | gain 0.008, 5 of 12 | gain 0.001, 6 of 12 | Not confirmed |

No single G1 run met both limits (best recall 0.356). G10 was not tested: the file has no timestamps.

## Limits

- One network, HTTPS traffic only according to the dataset's authors.
- Protocol and IP header bytes were rebuilt by rule, because the file has no such columns.
- The rehearsal before locking used CIC flows, which are also a training source, so it checked only that the code runs.
- Results were not recounted independently.

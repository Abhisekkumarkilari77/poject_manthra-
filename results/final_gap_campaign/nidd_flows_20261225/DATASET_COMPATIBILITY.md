# 5G-NIDD compatibility audit, fields-preserved file (25 December 2026)

No label column was loaded. This replaces the audit of `Combined.zip` in `../nidd_compat_20261225/`.

- File: `BTS1_BTS2_fields_preserved.zip`, 1,215,890 records, 113 columns. SHA-256 `625f4d178c8a8224018cdedaba09ae397c804853c8db0ee1108773fbcf8f2a9d`.
- Source: Fairdata dataset 9d13ef28-2ca7-44b0-9950-225359afac65, CC BY 4.0, downloaded 25 December 2026.

## Flows
| Step | Count |
|---|---|
| Records | 1,215,890 |
| Capture files (file offset restarts) | 20 |
| Flows after joining | 486,525 |
| Continuations with no start | 2 |
| Other protocols | 29,626 |
| Invalid | 0 |
| Duplicates of another flow | 285,927 |
| Kept (at most 20 copies) | 275,404 |

Median flow duration 23.14 s, 99th percentile 41.95 s, longest 1750.92 s.

## Limitations
1. **Join rule is inferred.** No flow identifier exists. In an estimate over the records, 0.16% of continuations had more than one possible earlier flow. The destination port is empty on most UDP records.
2. **Times are saved as mm:ss only,** so durations are added up from the short steps between records.
3. **Counters are per record.** Packet counts rise steadily in only 8.7% of long flows, so they are not running totals and are summed.
4. **Byte fields are undefined** in the README and the paper. Smallest packets are 54 (TCP) and 42 (UDP) bytes, so 14 Ethernet bytes per packet are removed.
5. **Argus timeouts differ** from those of the tools behind CIC-IDS2017 and UNSW-NB15.

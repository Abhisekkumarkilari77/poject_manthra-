# CIC-IDS2017 Friday: flows rebuilt from the raw capture

Run on 27 December 2026. Rules: `configs/g1g8_v2/cic_friday.json`, written before extraction and matching.
Numbers: `cic_friday_result.json`.

## Result: gate FAILED

| Check | Result | Limit | Met |
|---|---|---|---|
| Attack rows matched to a flow (288,917 rows) | 100.0% | at least 90% | yes |
| Attack flows that also match a row with a different label | 11.75% | below 1% | **no** |

The plan says to stop when a gate fails. The rule and the limit are unchanged.

## Capture
- Third-party mirror (`bvsam/cic-ids-2017` on Hugging Face), because the official CIC host did not resolve.
  Size and SHA-256 match the mirror's listing. There is no official checksum to compare with.
- 501,012 TCP and UDP flows, 222,988 matched to an attack row.
- Events moved by 1 hour: 0.01% match. Moved by 10 minutes: 12% to 14%.

## Where the conflicts come from (looked at after the failure; changes nothing)

| Attack | Matched flows | Also match a BENIGN row |
|---|---|---|
| DDoS | 62,896 | 41.5% |
| PortScan | 158,864 | 0.08% |
| Bot | 1,228 | 0% |

No flow matched two different attack types. The conflicts are all with BENIGN rows, mostly on DDoS.
The cause has not been established. Possibilities are the minute-only timestamps in the CSVs, the same
address and port pair being reused, or wrong labels.

The CIC rule counts BENIGN as a conflicting label. The UNSW pilot could not, because its list held attacks only.
Counting attack types only, the figure would be 0.0%. That is not the rule that was fixed, so it does not turn this
failure into a pass.

## Past work
Every file named in a `lock.json` has the same state as before the pilot.

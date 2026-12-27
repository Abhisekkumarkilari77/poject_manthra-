# UNSW-NB15 pilot: flows rebuilt from raw captures

Run on 27 December 2026. Rules: `configs/g1g8_v2/pilot.json`, written before any extraction or matching.
Numbers: `pilot_result.json`. **This says nothing yet about G1 or G8.** It only shows that rebuilt flows can be labelled.

## Result: gate passed

| Check | Result | Limit |
|---|---|---|
| Attack events matched to a flow (19,134 events within capture time) | 99.99% | at least 90% |
| Matched flows carrying two or more attack categories | 0.54% | below 1% |

- 8 captures, all hashes verified, gave 313,829 TCP and UDP flows. 16,115 (5.1%) are labelled attack.
- Sanity check, run after the gate: with every event moved by 1 hour, 0% match; by 10 minutes, about 5%.

## Limits
- The captures cover only part of the day. Of all 67,797 listed events on 18 February (UTC), 28% match.
  The gate uses events within capture time, a choice written down before matching.
- The folder is named `17-2-2015`, but the packets are dated 18 February in UTC.
- Flows come from `nfstream` with its own timeouts, so they differ from the flows in the published UNSW CSV files.
  A long flow may be cut in two where one capture file ends and the next begins.
- The ground-truth list covers the whole capture, including flows in the old study's set-aside groups.
  UNSW is therefore development data in this new study, never an untouched test.

## Past work
Every file named in a `lock.json` had the same state before and after. Two files listed in two older locks were already
missing before the pilot started. Flows stay under `Data_sets/raw_v2/`, which git ignores.

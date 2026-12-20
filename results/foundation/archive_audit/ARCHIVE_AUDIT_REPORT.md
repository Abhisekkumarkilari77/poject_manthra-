# Phase 1 — 5-Archive Integrity Audit Report

| dataset | archive | bytes | format | status | integrity_check | total_members | csv_members | error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CIC-IDS2017 | CIC-IDS2017.zip | 235102953 | zip | valid | crc_passed | 9 | 8 |  |
| CIC-IDS2017-Alt | GeneratedLabelledFlows.zip | 283876488 | zip | valid | crc_passed | 9 | 8 |  |
| UNSW-NB15 | UNSW-NB15.zip | 20615186474 | streaming_zip | valid | stream_listing_passed | 739 | 54 |  |
| ToN-IoT-Raw | TON-IOT.zip | 12235189771 | streaming_zip | incomplete_truncated | stream_listing_failed | 394 | 86 | tar: Truncated input file (needed 6840080 bytes, only 5885952 available)
tar: Error exit delayed from previous errors |
| ToN-IoT-Network | ToN-IoT-Processed-Network.zip | 3372481236 | zip | valid | central_dir_passed | 23 | 23 |  |

- Total CSV members discovered across all 5 archives: **179**
- Selected primary network CSVs (`8` CIC + `2` UNSW + `23` ToN-IoT): **33**
- Corrupted/incomplete archives: **1** (`TON-IOT.zip` truncated, superseded by CRC-verified `ToN-IoT-Processed-Network.zip`).
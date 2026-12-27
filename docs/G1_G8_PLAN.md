# Plan to attempt G1 and G8 with features from raw captures

Status, 27 December 2026: run as far as it can go. UNSW labelling passed, CIC Friday labelling failed, and the
exploratory runs met neither mark. See the three reports in `results/g1g8_v2/`. The text below is the original proposal.

## 0. Dataset freeze (decided 27 December 2026, overrides anything below)

**The CIC-IDS2017 Friday capture is the final dataset.** No further dataset, capture day or mirror is downloaded or added.
The allowed list is `configs/g1g8_v2/datasets.json`; `tests/g1g8_v2/test_datasets_frozen.py` fails if anything else appears.

What this removes:
- CIC-IDS2017 Monday to Thursday, IoT-23 full and any new test network.
- Phase 5, the one-time test on a never-used network. None is left.

So G1 and G8 can receive **development results only**. They stay open whatever those results show.

## 1. Raw captures (checked 27 December 2026)

| Dataset | On this computer | Usable raw captures |
|---|---|---|
| UNSW-NB15 | truncated 20.6 GB archive | **Yes:** 8 verified pcaps (about 16 GB), all from 17-2-2015, plus `NUSW-NB15_GT.csv` |
| CIC-IDS2017 | CSV files only | No. Official pcaps are a download of about 50 GB |
| IoT-23 (small version) | `conn.log.labeled` files (first 400 archive entries checked) | No. The full version (about 20 GB) includes pcaps |
| 5G-NIDD | one CSV | No |
| ToN-IoT | processed CSV files | No |
| HIKARI-2021 | flow CSV | No. Zenodo offers pcaps, but its labels have been used |
| `Original_PCAP/` | empty | No |

Tools: `nfstream` 6.6.0 and `dpkt` are installed. A 3 MB piece of one UNSW pcap gave 976 flows with 86 columns.
No Zeek, WSL distribution or Docker is needed. Free space on D: is 59 GB.

## 2. Keeping past work unchanged

- New paths only: `src/xids2/`, `scripts/g1g8_v2/`, `configs/g1g8_v2/`, `tests/g1g8_v2/`, `results/g1g8_v2/`.
- New data under `Data_sets/raw_v2/` (ignored by git). Existing archives are opened read-only.
- No edits to any file named in a `lock.json`, to old results, to the old gap statuses or to the paper.
- A guard test checks every existing `lock.json` before and after each phase.
- New code may import old functions but never changes them.

## 3. Phases

Each phase ends with a gate. If a gate fails, stop and report.

### Phase 0: setup
1. Create the folders and the guard test.
2. Fix the feature list, the label-matching rule and the final test network **before** any development.

Gate: all locks pass; the test network has raw captures, labels and has never been used in this project.
Candidates such as CICIoT2023 (very large, fetch selected pcaps only) or CIC-IoMT2024 come from the same lab as
CIC-IDS2017, so they are weaker evidence of independence. Sizes and labels still need checking.

### Phase 1: UNSW pilot (no download)
1. Copy the 8 pcaps out of the archive by offset (`results/final_gap_resolution_v9/unsw_members.json`), about 16 GB.
2. Make flows with `nfstream` (`statistical_analysis=True`), one file at a time, saved as parquet.
3. Label a flow as attack if addresses, ports, protocol and time overlap an event in the ground-truth file.
4. Check the time zone on a few known events.

Gate: at least 90% of ground-truth events on that day match a flow, and fewer than 1% of matched flows match
events of conflicting type. Without this, no later result means anything.

### Phase 2: CIC-IDS2017 (download about 50 GB, needs approval)
1. Download one day, check its MD5, extract flows, then delete that pcap before the next day.
2. Label by matching to the existing labelled CSVs (addresses, ports, protocol, time).

Gate: same matching limits as Phase 1.

### Phase 3: features
- Per direction: packet-size minimum, mean, spread and maximum; gaps between packets; TCP flag counts.
- Per flow: duration, packet and byte counts, protocol.
- Host behaviour: counts of recent connections and distinct destinations, using **earlier flows only**.
- Never used as features: IP addresses, port numbers, timestamps, capture or file names.

Gate: no single feature separates attack from normal almost perfectly (a sign of a lab artefact) without an
explanation written down.

### Phase 4: development
Train on one network, test on the other, both directions. This uses development flows only.

| Run | Purpose |
|---|---|
| A: old 13 features, new extraction | separates the effect of the extractor from that of the features |
| B: all new features | does richer information help? |
| C: stable features (same direction on every training network) | G8 |
| D: B or C plus 500 target labels chosen where the model is least sure | G1 |
| E: D plus a model of normal traffic, fitted on unlabelled target traffic | G1 |

Gate: G1 development recall is at least 0.80 with false alarms at most 0.05; G8 gain is above 0.01.
With only two training networks, "stable" is weak evidence. Adding IoT-23 full as a third would strengthen it.

### Phase 5: lock and test once
1. Freeze code, features, models and these marks in `configs/g1g8_v2/lock.json`:

| Gap | Mark, on the never-used network, six seeds |
|---|---|
| G1 | with 500 labels: recall >= 0.80 and false alarms <= 0.05 in **every** run |
| G8 | chosen features beat all features by macro-F1 > 0.01, with the interval above zero in **every** run |

2. Make test features without reading labels, save predictions, then open the labels once.

### Phase 6: report
Report pass or fail as it is, in a new report. Changing the paper or gap files is a separate decision.

## 4. Risks
- Label matching on rebuilt flows may fail (Phase 1 is there to find out early).
- UNSW captures cover one day only.
- CIC-IDS2017 has known label errors.
- Host-behaviour features can learn the lab's layout rather than the attack.
- 59 GB is tight: keep one large capture at a time.

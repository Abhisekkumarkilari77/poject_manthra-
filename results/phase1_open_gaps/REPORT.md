# Phase 1: work on Gaps 8, 2 and 7 without new downloads

24 December 2026. Rules: [configs/phase1_open_gaps.yaml](../../configs/phase1_open_gaps.yaml). **No gap status changed.** Two missing pieces now exist (one byte unit, a working V) and one safeguard was added.

| Gap | What was done | Result | Status |
|---|---|---|---|
| 8 | Checked byte counts against captures | Raw columns use different units; a conversion is confirmed | Still partial: UNSW and ToN-IoT captures missing |
| 2 | Built a V signal that works | V active in 18/18 runs, best single signal in 10/18, **fusion still loses** | Still failed: −24.1%, needs +10% |
| 7 | Sealed target labels, planted a leaked row | Both checks work | Still partial: needs a dataset never used before |

## Gap 8: byte counts

Code: [ip_bytes.py](../../src/data/ip_bytes.py), [run_phase1_bytes.py](../../scripts/run_phase1_bytes.py). Data: [all.csv](bytes/all.csv), [verdict.json](bytes/verdict.json).

The conversion was worked out on CIC Monday, one UNSW capture and one ToN-IoT file. It was then confirmed on four other CIC days, seven other UNSW captures and a ToN-IoT cross-check. Only flows with the same addresses, ports and packet count on both sides were compared.

| Dataset | Raw column counts | To get IP bytes | Flows compared (TCP / UDP) | TCP | UDP |
|---|---|---|---:|---|---|
| CIC-IDS2017 | Payload only | UDP: + 28 per packet. TCP: + header length + 20 per packet | 452,533 / 620,356 | Within 0–6 bytes per packet | Exact |
| UNSW-NB15 | IP bytes already | Nothing | 135,525 / 62,410 | Within 0–6 bytes per packet | Exact |
| ToN-IoT | `src_bytes`: payload only | Use `src_ip_bytes` | 711,761 / 3,080 | Exact | Exact |

"Exact" means at least 95% of flows are equal in every day, capture and direction. Each direction of a flow counts once. The 0–6 bytes match Ethernet padding of small packets.

- **The old parity table was wrong.** It called the raw byte columns "EXACT_MATCH". They are now marked `CONVERTIBLE`.
- **The Gap 1 V11 study mixed these units**, because it used the raw columns. Its byte-based results should not be relied on.
- `feature_mapping.yaml` was not edited. It is hash-locked by the sealed runs, and it already keeps raw bytes out of the models.

Limits: ToN-IoT was compared with a second exporter (nProbe), not a capture. ICMP and other protocols are not verified. CIC TCP totals for tiny packets can be up to 15% high because of padding.

## Gap 2: a working V

Code: [size_consistency.py](../../src/defense/size_consistency.py), [run_phase1_gap2.py](../../scripts/run_phase1_gap2.py). Data: [summary.csv](gap2/summary.csv), [gate.json](gap2/gate.json).

V now asks: is the mean packet size usual for this protocol, direction and packet count? It is fitted on source training traffic without labels. It uses bytes and protocol, which the classifier does not see. The fusion method is unchanged.

| Measure | Old V | New V |
|---|---:|---:|
| Runs where V is not constant on the target | 6/18 (8 of 200,000 flows) | 18/18 |
| Runs where V is the best single signal | 4/18 | 10/18 |
| Fusion against the best single signal | −16.0% | **−24.1%** |
| 95% lower bound | −32.9% | −41.5% |

**Why fusion still fails.** Its weights come from source data. There U looks excellent and V looks useless, so V gets about 0–2% of the weight. After transfer U becomes misleading and V helps. The score looks worse than before mainly because V made the single-signal comparison harder to beat.

V is not a strong error detector either. It ranks errors better than chance in 11/18 target runs.

This was one design, run once. Changing it now to suit these target results would be leakage. A next attempt must choose weights from shift simulated **inside the source**, and be fixed before it is run.

## Gap 7: sealed labels

Code: [label_vault.py](../../src/utils/label_vault.py). Tests: [test_phase1_open_gaps.py](../../tests/test_phase1_open_gaps.py).

- Target labels are replaced by a sealed object. Any use of it raises an error, including a direct `model.fit(X, y)`, which the old role check missed.
- Labels open only if a lock file names them and every saved output still has the same hash.
- A test plants one leaked row among 1,000 and the audit catches it.
- The Gap 2 run above used this: 36 output files and the config were locked first ([lock.json](gap2/lock.json)). Raw row identities did not overlap in any of the 18 runs.

Limits: this protects new scripts that use it, not older ones. It prevents accidents, not deliberate bypass. The frozen loader still reads labels before they are sealed. The first scoring attempt stopped on a reporting error after labels were opened; no result had been shown and the locked files were unchanged. These targets were studied before, so this is not independent confirmation.

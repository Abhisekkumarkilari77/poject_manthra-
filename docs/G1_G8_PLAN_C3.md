# G1 and G8, campaign c3: richer inputs

**Status: APPROVED by the user on 27 December 2026, before any code or run. The methods, steps, early stop and pass marks cannot change.**

## 1. Goal

Pass the development tests for G1 and G8 on CIC-IDS2017 and UNSW-NB15. This is step 1 of the InSDN rules
(`configs/g1g8_v2/reserved.json`). InSDN stays closed during this whole plan.

- **G1:** detect attacks on a new network, with few false alarms.
- **G8:** choose features that work better on a new network than using all of them.

## 2. Why richer inputs

| Finding | Evidence |
|---|---|
| With 13 features and one source network, time-ordered labels passed at most 6 of 12 runs | `results/g1g8_v2/recovery_c1/REPORT.md` |
| With 13 features and five source networks, 0 of 4 networks met either limit | `results/g1g8_v2/c2/REPORT.md` |
| With richer features and 500 random labels, recall from CIC to UNSW rose from 0.66 to 0.93 | `results/g1g8_v2/EXPLORE_REPORT.md` |
| With labels from the earlier half only, the same richer features passed 3 to 4 of 12 runs | `results/g1g8_v2/STEP2_REPORT.md` |

So richer inputs helped once, in one direction, in an easy setting. They have not been tested on all days of
CIC-IDS2017, or with labels that arrive in time order.

## 3. Data (already on this computer)

| Network | Where the richer inputs come from | Checked today |
|---|---|---|
| CIC-IDS2017, all five days | `GeneratedLabelledFlows.zip`, made with CICFlowMeter | Column names present |
| UNSW-NB15, 8 captures (about 3.8 hours) | `Data_sets/raw_v2/flows`, rebuilt earlier with NFStream | Column names present; 313,829 TCP and UDP flows |
| HIKARI-2021 | `ALLFLOWMETER_HIKARI2021.csv.zip`, same style of columns as CICFlowMeter | Column names present |

5G-NIDD, IoT-23 and ToN-IoT are left out. 5G-NIDD has other timing columns, made with another tool. The IoT-23 and
ToN-IoT files hold connection logs without the time between packets.

HIKARI-2021 was already released for development by the c2 approval. It has no usable times and no attack types.

## 4. The inputs

The 13 existing features stay. Up to 20 are added:

| Kind | Inputs | Number |
|---|---|---|
| Packet size, each direction | smallest, largest, spread | 6 |
| Time between packets | mean, spread and largest: forward, backward, whole flow | 9 |
| TCP flags | SYN, FIN, RST, PSH, ACK, each as a share of packets | 5 |

**Never used:** addresses, ports, times of day, file names, time-to-live, or counts of a host's other connections. Those can
teach the detector the lab instead of the attack.

**Agreement check.** UNSW comes from a different tool than CIC and HIKARI. CIC Friday exists in both tools, so the same flows
can be compared. An added input is kept only if, on flows paired one to one:
- the rank correlation between the two tools is at least 0.90, and
- at least 80% of flows differ by no more than 10% (or 1 ms, or 1 byte).

No label is read for this. If fewer than 8 of the 20 pass, stop.

## 5. Methods, fixed in advance

**G1: two candidates**

| Name | What it does |
|---|---|
| R1 | Random forest (200 trees) on the source networks, equal weight each, plus the 500 labels, all kept inputs |
| R2 | R1, plus a score for "unlike normal traffic", fitted on unlabelled, unscored flows of the new network (in step 6: earlier ones only) |

**G8: one rule**
- Keep an input only if it separates attack from normal in the same direction in every source network, with an AUC at
  least 0.05 away from 0.5 in each.
- If fewer than 5 remain, keep the 5 most consistent. No label of the new network is used for this choice.
- The detector and labels are the same as for G1, so only the inputs differ.

The alarm threshold is the cautious one of campaigns c1 and c2 (setting 0.2).

## 6. Steps

1. **Check the data.**
   - Units and byte definitions match across the three networks.
   - Every UNSW flow is linked to its row in the official UNSW table. Flows without a match are dropped. At least 90% must match, or stop.
   - Only open flow groups are used. Rows of sealed groups are removed before any label is read.
   - Run the agreement check of section 4.
2. **Write code and tests** in new files only: `research/g1_g8_c3/`, `results/g1g8_v2/c3/`. Nothing locked is changed.
3. **Choose the method on HIKARI-2021.** Sources: CIC and UNSW. Three seeds (11, 22, 42) and 500 random labels, because HIKARI
   has no usable times. The candidate with the higher mean macro-F1 is chosen.
4. **Early stop.** Stop here, and report, unless both hold on HIKARI-2021:
   - G1: mean recall at least 0.80 and mean false alarms at most 0.05.
   - G8: mean macro-F1 gain above 0.01.
5. **Freeze** the chosen method, inputs, code and settings by hash.
6. **Run the gates once** on CIC and UNSW: 2 directions, 6 seeds (11, 22, 42, 101, 202, 303), 12 runs. HIKARI is a second
   source in both directions.
7. **Report** every run, pass or fail.

**Labels in step 6.** At most 500, in 10 batches of 50, each arriving one hour late, in time order, as in campaign c1. Scored
flows are never labelled.
- CIC: first 100,000 flows watched, then blocks of 100,000, as in c1.
- UNSW: first 20% of flows watched, the rest in 20 equal blocks. Its captures hold too few flows for the c1 block size.

## 7. Pass marks (the same as campaigns c1 and c2)

| Gap | Mark, in 12 of 12 runs |
|---|---|
| G1 | Recall at least 0.80, false alarms at most 0.05, and macro-F1 above the same method without target labels |
| G8 | Macro-F1 gain over **all kept inputs** above 0.01, with the 95% time-block interval above zero |

A failed or missing run counts as not met.

**Also reported. These do not decide a pass, but they limit what may be claimed:**
- The 13 old features on the same flows. If they do as well, the richer inputs get no credit.
- The 500 labels alone, without source networks.
- Five random input sets of the same size as the G8 choice.
- Without near-copy flows.
- By attack type, seen and not seen among the labels.

## 8. After the gates

| Result | What happens |
|---|---|
| Both pass | Lock everything. With your approval, download InSDN and test once with the same marks |
| One passes | InSDN stays closed. The passing gap is reported as a development result only |
| Neither passes, or an early stop | InSDN stays closed. G1 and G8 stay open and are reported as future work |

There is no second version on these flows after step 6. After an early stop, the settings are not changed and tried again.

InSDN is described as made with CICFlowMeter, so it should have these inputs. Its columns have not been seen. They are checked after
the download and before any label is read. If a needed column is missing, the test is not run.

## 9. Weak points

- UNSW covers about 3.8 hours of one day, so it shows fewer situations than CIC.
- The CIC Friday capture failed an earlier labelling check. Here it is used only to compare the tools, never for labels.
- CIC and UNSW flows have been used in several earlier studies. A pass would be weak evidence until InSDN.
- The method is chosen on one network only.
- The CIC-IDS2017 table has known errors, and its tool may count flags wrongly. The agreement check should catch part of this.
- If G8 passes, its claim changes: from "better than all 13 features" to "better than all richer inputs".

## 10. How likely is it to work?

My judgement, not a measurement: **a pass of both is unlikely, and an early stop is the most likely result.**

- HIKARI was the hardest network in c2: 19.7% of attacks caught, against the 80% needed here.
- G1 must handle CIC attack types that appear before any label of their type. Recall on those was 0.32 in c1.
- For G8, choosing features has not given a reliable gain in any earlier study.

What it gives either way: a clear answer to whether richer flow inputs close the gap, which the paper now names as future work.

## 11. Cost

A rough guess: 1 to 2 hours to reach the early stop, and 2 to 3 more if the gates are run. No download.

## 12. What approval covers

1. Building and using the inputs above from files already on this computer.
2. The methods, steps, early stop and pass marks above, which then cannot change.

It does not cover downloading InSDN, a commit, or changes to the paper, slides or gap list.

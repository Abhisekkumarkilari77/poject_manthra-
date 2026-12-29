# Plan: labels in time order on CIC and UNSW (G1)

Status: **approved by the user on 29 December 2026 ("Approve and run"), with option 1 of section 8. Locked before any label was opened for this study.**

Marks: **[V]** measured in this project. **[P]** proposed, not tested.

## 1. Question and claim

> With at most 2,000 labels that arrive in time order, the detector catches at least 80% of attacks with at most 5% false alarms on a new network.

It holds only for networks whose records have start times and host addresses. This is easier than the original 500-label claim, which stays
"not met" whatever happens here. G8 is not part of this plan and stays open.

## 2. What we know

| Evidence [V] | Result |
|---|---|
| Study c1, time order, 500 labels, 13 inputs (arm A3) | CIC to UNSW: 6 of 6 runs passed. **UNSW to CIC: 0 of 6**, recall 0.25 to 0.39, false alarms 0.07 to 0.12 |
| Why CIC failed | 99% of its scored attacks were of a type not labelled yet. Recall on DoS, its largest type, was 0.02 |
| `label_choice_g1`, whole period, 2,000 labels | The 12 counts raised IoT-23 from 0.58 to 0.84 and 5G-NIDD from 0.82 to 0.999. Random labels were as good as chosen ones |
| Same study, attack types without any label | Recall 0.996 on 5G-NIDD and 0.93 on IoT-23 (57 flows only). The threshold was an upper limit |
| Raw-capture study with about 60 inputs, four of them host counts | Labels from the earlier half only: at most 4 of 12 runs |

**The hard limit, measured from times only:** on CIC, 102,766 flows arrive in 11 minutes on Wednesday (10:44 to 10:55) and 101,919 in 40 minutes on
Friday. A label that takes one hour cannot help during such a burst. So the real question is: **can the detector catch attack types nobody
has labelled yet?**

## 3. What is new compared with c1

| | c1 | Here | Why |
|---|---|---|---|
| Inputs | 13 | 25 (13 + 12 counts) | A flood is visible in the counts, even without its label |
| Source networks | 1 | 4 | The others hold floods and scans that CIC or UNSW alone lacks |
| Labels | 500 | at most 2,000 | |
| First labels | after scoring began | one hour before the first scoring | In c1 the first block ran without target labels, and source-only gave about 65% false alarms on CIC |
| Detector update | at the next block | as soon as a batch arrives | Same number of updates, less waiting |
| Threshold | bound with error 0.2 | bound with error 0.005 | False alarms were too high on CIC; all 12 runs must hold at once |

These change together, so arms B to E in section 6 show which one matters.

## 4. Data

- **Tested networks:** CIC-IDS2017 (1,690,543 open flows) and UNSW-NB15 (1,322,922). The sealed 20% stays closed.
- **Sources:** the other four of CIC, UNSW, IoT-23, ToN-IoT and 5G-NIDD. The tested network is never a source.
- **HIKARI-2021 is left out**, because its records have no start times. It counts as **not solved**.
- Tables with the 12 counts already exist in `context_g1_g8/data/`. No download. Addresses and ports are never inputs.
- All five networks were used before, so every result is **development evidence**.

## 5. Method, fixed in advance [P]

**Time.** Flows run in order of start time. A flow counts as finished when the minute in which it ends is over, because the counts use that whole
minute. The first 100,000 flows are watched, not scored. Then come blocks of 100,000.

**Labels.** Asked only for finished flows in the 10% annotation lane; lane flows are never scored. Random choice.
- 200 labels one hour before scoring starts, then 112 at the start of every block. Each arrives one hour later.
- In all 1,992 on CIC and 1,656 on UNSW. A dry run without labels showed that no scored flow comes before the first batch.

**Detector.** Random forest, 200 trees, *plain* inputs. This combination had the best worst network in `label_choice_g1` (0.835).
It learns from the arrived labels plus 2,000 flows from each source network. Weights as in c1: the arrived labels together count five times as much as all
source flows together.

**Two versions:**
- **D1:** as above.
- **D2:** D1 plus one more input, a score for "unlike normal traffic" (isolation forest on normal flows, code of study c2). It is meant for unlabelled attack types.

**Threshold.** Set from arrived normal labels only, scored by models that did not train on them (5 folds). The bound on the false alarm rate must stay at or
below 0.05 with error 0.005. At least 104 normal labels are needed; until then the last working detector stays.

## 6. Steps, all in one run

**Step 1. Build and test.** New folder `time_order_g1/`; no existing file is changed. Tests:
- no label is used before it arrives, none is asked for an unfinished flow, never more than 2,000;
- no scored flow is ever labelled, and no input or threshold uses a later flow;
- sealed flows are never read, and the tested network is never a source;
- repeating a run gives the same result;
- a trial with made-up labels gives chance level.

**Step 2. Lock.** Rules, code, settings and data by hash.

**Step 3. Choose D1 or D2, without CIC or UNSW as test.** On IoT-23, ToN-IoT and 5G-NIDD, with the split and the 2,000 random labels of `label_choice_g1`, seeds 11,
22 and 42: remove all labels of one attack type, train, and measure recall on that type. Every type with at least 100 scored flows takes a turn.
- The version that keeps false alarms at or below 0.05 on more networks wins.
- If equal: the higher mean recall on the removed types. Within 0.005: D1, the simpler one.

**Step 4. Final development runs, once.** CIC and UNSW, seeds 11, 22, 42, 101, 202, 303 = 12 runs.

| Arm | What | Purpose |
|---|---|---|
| **A** | 25 inputs, 4 sources, at most 2,000 labels in time order | **Decides** |
| B | A with the 13 old inputs | Do the counts help? |
| C | A with a quarter of every batch (at most 500 labels) | Does the number of labels matter? |
| D | A without source networks | Do the sources help? |
| E | A with 2,000 random lane labels from the whole period | Is time order the problem? Not usable in practice |
| F | Sources only, no labels | Needed for the macro-F1 rule |

**Step 5. Report**, pass or fail.

## 7. Pass mark

Arm A, in **every one of the 12 runs**: recall >= 0.80, false alarms <= 0.05, and macro-F1 above arm F on the same flows.

| Result | What may be said about G1 |
|---|---|
| A passes 12 of 12 | Met in development, in time order, with 2,000 labels. **Not filled** until an unused network confirms it |
| A fails, E passes 12 of 12 | Works only when labels cover the whole period. G1 stays open; the paper can state this limit |
| Both fail | G1 stays open |

A pass is called **weak** if fewer than 12 runs pass without near copies of labelled flows, or if a rule that only remembers which hosts attacked
passes 12 of 12 as well.

Always reported: every run, every attack type, recall on types **labelled** and **not yet labelled**, attackers without a labelled attack, and A
against B to E run by run. Only arm A decides. After step 4 nothing is changed and tried again.

## 8. Decision needed before any result: InSDN

InSDN is the only unused network. The standing rule opens it only if G1 **and** G8 pass.

- **Option 1 (recommended):** as you chose for the last two studies, a full 12 of 12 for arm A may open InSDN once, for this study only, after everything
  is locked. A weak pass may not. The download still needs its own yes. InSDN could then not be used for G8 later.
- **Option 2:** keep the standing rule. The best possible outcome is then "met in development".

It is not known whether InSDN records hold start times and addresses. If not, it cannot serve as the final test.

## 9. Weak points

- **Most of CIC's attacks are floods in short bursts**, and labels come too late for them. A pass depends almost fully on catching unlabelled types.
- The other three networks have been used to develop the counts, so step 3 may look better than CIC will.
- CIC attacks come mainly from few machines, so host counts may help more there than in real use.
- One hour of delay, 100,000 flows per block and the 10% lane are assumptions taken from c1.
- CIC times are exact only to the minute.
- Several earlier G1 studies already used CIC and UNSW. The more often we try, the less a pass on them alone proves.

## 10. How likely is it to work?

My judgement, not a measurement:
- **CIC to UNSW:** likely to pass, as in c1.
- **UNSW and others to CIC:** better than c1, but recall of 0.80 in all six runs is unlikely.
- **All 12 runs:** unlikely, roughly 1 in 10.

A fail is still useful: it shows how much of the problem is the inputs, the labels, the sources or time order. I suggest making this the **last G1 study**
and finishing the paper with its result either way.

## 11. Cost

- Building and testing: about 30 minutes.
- Computing: about 2 to 3 hours, with three runs side by side. Basis: about 4,900 trainings; a similar one took 2.7 seconds today.
- No download.

## 12. What approval covers

Steps 1 to 5 inside `time_order_g1/`. Not covered: the InSDN download, commits, pushes, or changes to the paper, slides or gap list.

## 13. Details fixed before the lock

Written after the code and its trials with made-up labels, before any real label was used here.
- **Source flows:** 1,000 normal and 1,000 attack flows per network, drawn at random. Another 1,000 normal flows per network set the threshold of arm F (4%
  false alarms on them, as in c1).
- **CIC flows count as finished one minute later** than the rule in section 5, because CIC start times are cut to the minute.
- **If the arrived labels cannot support a threshold**, the last working detector stays. At the start that is arm F's. Arm D has none, so it raises no alarm.
- **Arm C** uses the first quarter of each random batch of arm A: 50, then 28 (498 on CIC, 414 on UNSW).
- **Arm E** draws its 2,000 labels at random from all lane flows. **Arm B** uses the 13 old inputs in the source networks too.
- **Step 3:** the false alarm rate of a network is the mean over its seeds and removed types; recall is averaged per network, then over networks. If the
  labels cannot support a threshold, arm F's detector is used there too. CIC and UNSW are sources in step 3, never the tested network.
- **Host rule:** the code of `context_g1_g8`, fed with the arrived labels, with its best threshold found from the answers. So it gets an advantage.
- **Near copies:** scored flows with the same packets, bytes and protocol as any label that arrived in that run, also when it arrived later.
- **Rounding:** two threads add tree votes in varying order, so scores can differ by about 0.0000000000000002 between identical runs. Alarms did not change
  in any test.
- **Checks before the lock:** 16 tests passed. With made-up labels, recall equalled the false alarm rate in all six arms on both networks, and false alarms
  stayed below 5%.

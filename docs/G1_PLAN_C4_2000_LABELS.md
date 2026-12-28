# G1 plan c4: 2,000 labelled flows of the new network

Status: **DRAFT, written 28 December 2026. Not approved. No code written and nothing run.**

## 1. Goal and claim

> With at most 2,000 labelled flows of a new network, the detector catches at least 80% of attacks with at most 5% false alarms.

This is a **new and easier claim** than the 500-label one. The 500-label result stays "not met" whatever happens here.
G8 is not part of this plan and stays open.

## 2. What we already know

| Evidence (500 labels) | Result | What it tells us |
|---|---|---|
| 250 attacks and 250 normal flows, picked by their true label from the whole period, CIC and UNSW | 11 of 12 runs passed (c1, arm O0) | Close, but nobody can pick this way in practice: it needs the answers first |
| Labels asked in time order, CIC and UNSW | at most 6 of 12 (c1, arms A1 and A3) | Attack types that were not labelled yet are missed |
| UNSW to CIC in time order, arm A3 | mean recall 0.32 | This is the hardest part |
| Random labels, other networks (c2) | recall 0.76 ToN-IoT, 0.66 IoT-23, 0.44 5G-NIDD, 0.20 HIKARI | Four networks still below 0.80 |

How many attacks would 2,000 random labels hold? About 325 on CIC, 80 on UNSW (all open flows) and 170 on HIKARI.
With 500 labels it is about a quarter of that.

**So the plan changes two things: how many labels, and which flows are labelled.**

## 3. Data

Only data already on this computer: CIC-IDS2017, UNSW-NB15 (open flow groups only), 5G-NIDD, IoT-23, ToN-IoT, HIKARI-2021.
The old 13 inputs are used, because the 8 richer inputs did not help in c3. All six networks were used before, so
every result here is **development evidence**, not an independent test.

## 4. How the 2,000 labels are picked

Labels may only be asked in the 10% annotation lane. Flows in the lane are never scored.

| Way | First half | Second half |
|---|---|---|
| **S1 random** | 1,000 random flows | 1,000 random flows |
| **S2 guided** | 1,000 random flows | 500 flows least like any labelled flow, and 500 where the detector is least sure |

- S2 aims to find attack types that random picking misses.
- **The alarm threshold is always set from randomly picked labels only.** Guided labels are not typical traffic and would distort the false alarm rate.

## 5. Methods, fixed in advance

| Method | Training data | Labels |
|---|---|---|
| L1 | 2,000 labels alone | S1 |
| L2 | source networks + 2,000 labels | S1 |
| L3 | 2,000 labels alone | S2 |
| L4 | source networks + 2,000 labels | S2 |

All use a random forest with 200 trees, the c1 and c2 weights, and the cautious threshold (4% target, alpha 0.2).
No other model, tree count or threshold is tried.

## 6. Steps

**Step 1. Build and test the code.** New folder `research/g1_c4/`; old files are not changed. Tests: no scored flow is
ever labelled, no future label is used, never more than 2,000 labels, guided labels never set the threshold, sealed groups
are never read, and the later steps refuse to run after an early stop. Each network must have at least 4,000 lane flows;
otherwise the study stops.

**Step 2. Choose the method on four networks.** 5G-NIDD, IoT-23, ToN-IoT and HIKARI-2021 each take a turn as the new
network, with the other five as sources. Seeds 11, 22, 42. Each method also runs with 500 and 1,000 labels, to draw a
curve. Only the 2,000-label results choose. The method with the best macro-F1 on its worst network is kept.

**Step 3. Early stop.** Go on only if the kept method reaches mean recall >= 0.80 and false alarms <= 0.05 on **at least 3 of the 4**
networks. This is the c2 rule, not relaxed. Otherwise write the report and stop.

**Step 4. Freeze.** Code, settings, method and data are locked by hash.

**Step 5. Final development runs, once.** CIC and UNSW, two directions, six seeds (11, 22, 42, 101, 202, 303) = 12 runs.
The tested network is never a source; the other five are. Two tests:

| Test | How labels arrive |
|---|---|
| **T1 time order (main)** | Up to 125 labels before every block of 100,000 flows, half of them picked by S2 if S2 was chosen. Each label arrives one hour late. At most 2,000 in all: 2,000 on CIC, 1,625 on UNSW |
| **T2 whole period** | 2,000 labels from anywhere in the period, picked by S1 or S2. Never picked by their true label, unlike arm O0 |

**Step 6. Report**, whatever the result.

## 7. Pass marks

Every one of the **12 of 12** runs needs recall >= 0.80, false alarms <= 0.05, and macro-F1 above the source-only detector.

| Result | What may be said about G1 |
|---|---|
| T1 passes 12 of 12 | Met in development, in time order, with 2,000 labels |
| Only T2 passes 12 of 12 | Narrower: met in development only when labels cover the whole period |
| Neither passes | G1 stays open |

If a passing test falls below 12 of 12 once near copies of labelled flows are removed, it is called a **weak pass**.

Also reported: 500 against 2,000 labels, attacks in the labels, recall for types never labelled, and results by attack type.

## 8. The independent test (your decision, before step 1)

Even a full pass does not make G1 **filled**. That needs one test on an unused network, and InSDN is the only one reserved.
Its rule says it opens only if **G1 and G8 both** pass. G8 is not in this plan, so InSDN would stay closed.

- **Option A:** keep the rule. The best possible outcome is "met in development".
- **Option B:** change the rule now, before any result, so that a T1 or T2 pass alone may open InSDN for G1. InSDN could then
  not be used for G8 later. The download would still need its own approval.

Changing this rule after seeing results would not be fair.

## 9. Weak points

- Every network has been used before, and this claim was chosen after 500 labels failed.
- 2,000 labels cost an analyst four times the work of 500.
- Guided picking can waste labels on strange but harmless flows.
- A new attack type can appear after the last label. No label count fixes that.
- 5G-NIDD, IoT-23, ToN-IoT and HIKARI flows are drawn at random, so step 2 does not test time order.

## 10. How likely is it to work?

- **Step 3 is the biggest risk.** HIKARI (0.20) and 5G-NIDD (0.44) are far from 0.80, and only one network may miss.
- **T2 has a better chance than T1**, because its labels can cover every attack type. It is still uncertain: the 11 of 12 result had
  250 attacks among its labels, while 2,000 random UNSW labels hold only about 80.
- **T1 is unlikely to pass**, because of UNSW to CIC.

The most likely result is an early stop. Even then, the label curve is a useful result for the paper.

## 11. What approval covers

Steps 1 to 6 on this computer. It does not cover a download, a commit, or changes to the paper, slides or gap list.
After an early stop or after step 5, settings are not changed and tried again.

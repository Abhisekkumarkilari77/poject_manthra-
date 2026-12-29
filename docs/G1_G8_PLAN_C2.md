# G1 and G8, campaign c2: many source networks

**Status: APPROVED by the user on 27 December 2026, before any code or run. The methods, steps, early stop and pass marks cannot change.**

## 1. The two gaps

- **G1:** detect attacks on a new network, with few false alarms.
- **G8:** choose features that work better on a new network than using all 13.

## 2. Why the earlier attempts failed

| Finding | Evidence |
|---|---|
| Without labels from the new network, no method met the G1 limits | `results/phase2_5/REPORT.md` |
| With 500 labels in time order, CIC still fails: 99% of its scored attacks were of types not yet labelled, and recall on them was 0.32 | `results/g1g8_v2/recovery_c1/REPORT.md` |
| 8 of 13 features point in opposite directions in CIC and UNSW | `results/phase1_audit/feature_contract.csv` |
| Chosen features did no better than random ones of the same number | `results/phase2_5/REPORT.md`, `results/g1g8_v2/recovery_c1/REPORT.md` |

All of these had **one** source network. One network shows too few attack types (G1). It also cannot show which
features keep their direction across networks (G8).

## 3. The new idea

Learn from **five** source networks instead of one. The new network is always left out of training.

| New network | Source networks |
|---|---|
| CIC-IDS2017 | UNSW-NB15, 5G-NIDD, IoT-23, ToN-IoT, HIKARI-2021 |
| UNSW-NB15 | CIC-IDS2017, 5G-NIDD, IoT-23, ToN-IoT, HIKARI-2021 |

No download is needed: flow files with the same basic counts already exist for the four other networks.

**This needs your approval, because it changes a rule.** Until now the four other networks were for one-time tests
only, "never tune on them". Those tests are finished and their results stay as reported. After this campaign
they can never again count as independent tests.

## 4. Methods, fixed in advance

**G1: three candidates**

| Name | What it does |
|---|---|
| M1 | Random forest (200 trees) on all source networks, each with equal weight, plus the 500 labels |
| M2 | M1, with each network scaled by its own earlier, unlabelled flows |
| M3 | M2, plus a score for "unlike normal traffic", aimed at attack types not seen before |

The 500 labels come as in arm A3 of campaign c1: 10 batches of 50, one hour late, in time order, with the same cautious
threshold.

**G8: one candidate**

- Keep a feature only if it points toward attack in the same direction in at least 4 of the 5 source networks.
- If fewer than 3 features remain, keep the 3 most consistent. No label of the new network is used for this choice.
- The detector and labels are the same as for G1, so only the features differ.

## 5. Steps

1. **Check the data.** Confirm that the four networks' labels can be read without opening a sealed file, that units match,
   and which attack types each one has. If a network fails, drop it and record why. With fewer than 4 sources, stop.
2. **Write code and tests** in new files only: `research/g1_g8_c2/`, `results/g1g8_v2/c2/`. Nothing locked is changed.
3. **Choose the method without CIC or UNSW as the new network.** Each of the four other networks takes a turn as
   the new one, with three seeds. The candidate with the best worst-network macro-F1 is chosen. These turns use 500 random
   labels, because not all four networks have usable times.
4. **Early stop.** Stop here, and report, unless both hold:
   - G1: mean recall at least 0.80 and mean false alarms at most 0.05 on at least 3 of the 4 networks.
   - G8: mean macro-F1 gain above 0.01 on at least 3 of the 4 networks.
5. **Freeze** the chosen method, code and settings by hash.
6. **Run the gates once** on CIC and UNSW: 2 directions, 6 seeds (11, 22, 42, 101, 202, 303), 12 runs.
7. **Report** every run, pass or fail.

## 6. Pass marks (the same gates as campaign c1)

| Gap | Mark, in 12 of 12 runs |
|---|---|
| G1 | Recall at least 0.80, false alarms at most 0.05, and macro-F1 above the same method without target labels |
| G8 | Macro-F1 gain over all 13 features above 0.01, with the 95% time-block interval above zero |

A failed or missing run counts as not met.

**Also reported. These do not decide a pass, but they limit what may be claimed:**
- Against the 500 labels alone. If the source networks do not help in every run, the claim must say that the labels do the work.
- Against five random feature sets of the same size. If the choice is no better, feature selection gets no credit.
- Without near-copy flows.
- By attack type, seen and not seen among the labels.
- For UNSW: without ToN-IoT, because both come from UNSW Canberra.

## 7. After the gates

| Result | What happens |
|---|---|
| Both pass | Lock everything. With your approval, download InSDN and test once with the same marks and six seeds (`configs/g1g8_v2/reserved.json`) |
| One passes | InSDN stays closed. The passing gap is reported as a development result only |
| Neither passes | InSDN stays closed. G1 and G8 stay open and go into the paper as future work |

If InSDN has no usable times, its 500 labels are drawn at random and the claim must say so.
There is no second version on the CIC and UNSW flows after step 6.

## 8. How likely is it to work?

My judgement, not a measurement: **a pass of both is unlikely.**

- G1 has a better chance than before, because more attack types are seen in training. But web attacks and botnet
  traffic can look like normal traffic in these 13 features, and one weak run out of 12 is a failure.
- G8 is the harder one. With 500 labels, using all 13 features has been hard to beat.
- CIC and UNSW open flows have been scored in several earlier studies, so even a pass is weak evidence until InSDN.

The useful part either way: it tests whether more source networks help, which this project has not tried.

## 9. Cost

A rough guess from campaign c1 (about 30 minutes for G1 and 80 for G8): 3 to 4 hours of computing. No download.
The early stop in step 4 could end it sooner.

## 10. What approval covers

1. Using 5G-NIDD, IoT-23, ToN-IoT and HIKARI-2021 for training and method choice.
2. The methods, steps, early stop and pass marks above, which then cannot change.

It does not cover downloading InSDN, a commit, or changes to the paper or gap status.

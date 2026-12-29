# Plan: inputs that look across many flows (G1 and G8)

Status: **APPROVED by the user on 28 December 2026, with both recommended choices of section 12. Steps 0 to 2 may run.**

Marks: **[V]** measured in this project. **[L]** reported in a paper (read as abstract only). **[P]** proposed, not tested.

## 1. Why this plan

The last study stopped at its first check [V] (`advanced_g1_g8/results/REPORT.md`). Best recall at 5% false alarms with up to 40,000 labels:

| Network | Recall | Mostly missed |
|---|---|---|
| 5G-NIDD | 0.70 | UDP flood: about half |
| HIKARI-2021 | 0.50 | about half of the attacks; no types given |
| IoT-23 | 0.82 | Okiru 0.18, heartbeat 0.37, C&C 0.45 |
| ToN-IoT | 1.00 | little |

On 5G-NIDD about 25% of the flows have the same 13 inputs as a flow of the other class. One flow of a flood can look normal.
Thousands of them to one host in a minute do not. So the new inputs describe **what a host did in the last minutes**.

**Goal and marks, unchanged:** G1: recall >= 0.80, false alarms <= 0.05, macro-F1 above source-only, in 12 of 12 runs, with at most 2,000
labels. G8: chosen inputs beat all inputs by > 0.01 macro-F1, 95% interval above zero, in 12 of 12 runs.

**No promise:** this may fail again.

## 2. What the data allows (checked today, without reading labels)

| Network | Start time | Host addresses | Usable |
|---|---|---|---|
| CIC-IDS2017 | to the minute (Monday: second) | yes | yes |
| UNSW-NB15 | to the second | yes | yes |
| IoT-23 | finer than a second | yes | yes |
| ToN-IoT | to the second | yes | yes |
| 5G-NIDD | minute and second, **hour missing** | yes | yes, after rebuilding the hour: rows are nearly in order, with 14 hour changes |
| HIKARI-2021 | **none** | yes | **no** |

**HIKARI must be left out.** It was the hardest network, so this makes the study easier. Every report must say so. Even a full pass covers
only networks whose records hold start times and host addresses, and HIKARI counts as **not solved**.

## 3. What was tried before

- `src/xids2` added four counts (flows, hosts and ports per sender; flows per receiver) among about 60 other inputs, on CIC Friday and eight UNSW
  captures [V]. With 500 labels, recall from CIC to UNSW rose from 0.66 to 0.93. No setup passed 12 of 12. The four counts were never tested alone.
- With labels from the earlier half only, that gain mostly did not hold: at most 4 of 12 runs passed [V].
- Study c3 left such counts out on purpose, because they can teach the detector the lab instead of the attack.

**What is new:** counts tested on their own, on five networks, measured alike, with checks for that very risk.

## 4. What the research says

| Finding [L] | Use here |
|---|---|
| Profiles per sender and time window beat single flows in most random and host-based splits, but **fell when split by time** ([Janati 2026](https://consensus.app/papers/details/w:bab47b87-7365-4135-b530-22d2634adf80/?utm_source=claude_desktop)) | Main idea, and main warning |
| Time information raised F1 by up to 3% for attack or normal ([Luay 2026](https://consensus.app/papers/details/w:e0670e17-786c-4d81-94c1-0c88c1de388e/?utm_source=claude_desktop)) | Expect modest gains |
| Host windows still lost much accuracy on another network ([Raskovalov 2024](https://consensus.app/papers/details/w:0262cb7b-36ce-45c6-8fa8-43c4d18a9f73/?utm_source=claude_desktop)) | Target labels stay necessary |
| Context helps when attacks leave a trace over time, if tested strictly in time order ([El Mahdaouy 2026](https://consensus.app/papers/details/w:e096ad5f-96e0-4cc1-b4fd-69d57d28e042/?utm_source=claude_desktop)) | Only past flows are counted |
| Counting contacts fails when many hosts share one address; share of traffic on one link works then ([Hasibuzzaman 2026](https://consensus.app/papers/details/w:c74197cc-fab4-494e-9140-686ce7db4641/?utm_source=claude_desktop)) | Both kinds are used |
| Lab addresses and recording times can inflate results; random splits raised recall by up to 14% ([Roy 2026](https://consensus.app/papers/details/w:a5c565e1-bf84-4661-a32a-fed72743a029/?utm_source=claude_desktop)) | Splits by host and time, section 6 |
| Benchmark datasets have design faults that bias results ([Flood 2024](https://consensus.app/papers/details/w:f220761d-b670-4413-b456-ac973e73e527/?utm_source=claude_desktop)) | Stated as a limit |

## 5. The new inputs [P]

**Window.** All times are rounded down to the minute, because CIC gives no more. A flow is judged at the end of the minute `T` in which it
finished, so an alarm comes at most 60 seconds later. Only flows **finished** in the window up to `T` count. Nothing later is used.

`S` = sender, `D` = receiver, `W5` = last 5 minutes, `W30` = last 30 minutes. `n` = number of finished flows.

| # | Input | Formula | Meant to catch |
|---|---|---|---|
| 1 | Sender flows | log(1 + n(S, W5)) | floods, scans |
| 2 | Sender's receivers | log(1 + number of different D) | host scan |
| 3 | Sender's ports | log(1 + number of different target ports) | port scan |
| 4 | Sender no-reply share | flows without a reply / n(S, W5) | scans, floods |
| 5 | Receiver flows | log(1 + n(D, W5)) | flood on a target |
| 6 | Receiver's senders | log(1 + number of different S) | distributed flood |
| 7 | Receiver no-reply share | flows without a reply / n(D, W5) | overloaded target |
| 8 | Pair flows | log(1 + n(S, D, W5)) | password guessing, flood |
| 9 | Pair focus | n(S, D, W5) / n(S, W5) | traffic on one link |
| 10 | Pair sameness | share of the pair's flows with its most common packet and byte counts | machine-made traffic |
| 11 | Pair regularity | minutes with a flow of the pair in W30 / 30 | heartbeat, C&C |
| 12 | Sender growth | log(1 + n(S, W5)) - log(1 + n(S, W30) / 6) | sudden start |

With the 13 old inputs this makes **25**. Addresses and ports are used for counting only. They are never inputs and are not saved in the tables.

**Two forms.** *Plain*: as above. *Relative*: the counts (1, 2, 3, 5, 6, 8) become their rank among that network's own flows of the past hour,
without labels, because a busy network has larger counts. One form is chosen in step 3.

**The same counting everywhere**
- CIC and UNSW hold sealed flow groups (20% of their tables). They are removed before counting, so counts there are too low. The other
  networks are thinned by the same group rule to 80%, so all are measured alike. A sealed flow is read only far enough to find its group, as in all earlier studies; its label is never read.
- Counting uses all flows of a network before the cap of 20 copies. In CIC and UNSW an extra copy counts only if its group is open.
- IoT-23 captures hold up to 74 million flows. Only the first 10 million of each capture are read, for every capture alike. That needs a new sample.
- 5G-NIDD has several records per flow. They are joined first, as in its earlier test.

## 6. Guarding against learning the lab

In a lab the attacker's machine may do nothing but attack. Then host counts can act like a name tag. So:

1. **Split by host and time.** Labelled and scored flows never share a sender within the same 10 minutes. Scored flows of that sender within
   5 minutes of a labelled stretch are dropped, and so are copies of labelled flows.
2. **Name-tag check.** A simple rule that only remembers which hosts attacked in the labels is scored on the same flows. If it comes within
   0.01 recall of the detector on most networks, the result is called a **weak pass**: it may only show that lab machines are easy to recognise.
3. **New attackers.** Recall is also given for senders with no labelled attack. Below 0.80 there: weak pass.
4. **New inputs only** and **old inputs only** are both reported.

## 7. Steps

**Step 0. Lock.** Approval, plan hash, settings, SHA-256 of all project files. Same isolation rules as `advanced_g1_g8/PLAN.md`, section 4:
everything stays in `context_g1_g8/`, existing files are only read.

**Step 1. Build the tables.** For all five networks. Measure the time on small captures first. Stop if any of these fails:
- fewer than 99% of the flows get a valid minute and both addresses;
- a rebuilt 5G-NIDD time runs backwards by more than 60 seconds within a stretch;
- the 13 old inputs differ from the existing tables for flows present in both;
- counts differ from a slow, simple recount on 2,000 random flows.

**Step 2. Is 80% reachable? (no download)** Same check as last time, with the split of section 6: IoT-23, ToN-IoT, 5G-NIDD; up to 40,000 labelled and
100,000 scored flows; random forest and LightGBM; seeds 11, 22, 42, 101, 202, 303; plain and relative form; old 13 on the same flows.
- **Stop rule:** the best recall at 5% false alarms must reach **0.80 on all three** networks. This is an upper limit, so a network below 0.80 here
  could not pass later. It is stricter than last time (two networks below 0.75), because the hardest network is gone.

**Step 3. Choose the method, with at most 2,000 labels.** As `advanced_g1_g8/PLAN.md`, sections 5.2 to 5.5 (guided labels, four detectors, mix,
student, exact threshold) and step 4 there, but with 25 inputs, three networks in turn, and the other four networks as sources.
The form (plain or relative) is the one with the better worst network in step 2. TabICLv2 needs a 110 MB download: **I ask first**.
Without it, detectors E3 and E4 are used.

**Step 4. Early stop and freeze.** G1 goes on only if **all three** networks have mean recall >= 0.80 and false alarms <= 0.05. G8 goes on only with a gain
> 0.01 on all three. Then everything is locked by hash.

**Step 5. Final development runs, once.** CIC and UNSW as the new network, six seeds, 12 runs. T1: labels in time order, one hour late (main test).
T2: labels from the whole period. Same marks, same reading as the last plan.

**Step 6. Report**, pass or fail. Settings are not changed and tried again after a stop or after step 5.

## 8. G8 part

Selection as in `advanced_g1_g8/PLAN.md`, section 7, with sizes 6, 10, 14 and 18 out of 25. "Keep all" counts as a fail.
Compared with all 25, five random sets of the same size, and the old 13. If only "25 beats 13" holds, that is a finding about new inputs, **not** G8.

## 9. Comparisons and statistics

- **One change at a time (step 3 networks):** without new inputs; without sender, receiver or pair inputs; without W30 inputs; plain against relative;
  all random labels; no source networks. Holm correction over these rows.
- **Intervals:** 2,000 resamples of whole 10-minute blocks, paired on the same flows.
- **By attack type**, seen and not seen among the labels. **By network**, never only as an average.
- **Checks in code before step 2:** no future flow in any count; no sealed flow read; labelled and scored flows apart by host and time; never above
  2,000 labels in step 3 and later; same seed, same result; later steps refuse to run after a stop.

## 10. If it fails

| Seen | What it means |
|---|---|
| Step 1 stops | The records cannot be compared fairly. Report it |
| 5G-NIDD still below 0.80 | Even patterns across flows do not separate these floods. G1 stays open; the paper can state this limit with evidence |
| High in step 2, low in step 3 | 2,000 labels are too few |
| T2 passes, T1 fails | Works only if labels cover the whole period. G1 stays open for real use |
| Only a weak pass | Reported as weak. InSDN would be the real test |

## 11. Honest view

- **Better chance than last time to pass the reachability check**, because floods, scans and heartbeats are group patterns. My judgement, not a measurement.
- **A full G1 pass is still unlikely.** Time order was the main failure in study c1, and new inputs do not label unseen attack types.
- **G8 stays unlikely.** More inputs give selection more to remove, but selection showed no average gain in the last three studies.
- The new inputs were picked **after** seeing which attacks were missed on these networks. So good results there are development evidence only.

## 12. Decisions

**Decided by the user on 28 December 2026: 1 = accept, 2 = yes.**

1. **HIKARI left out**, with the limit of section 2 in every report. There is no fair way to include it. **Recommended: accept.**
2. **InSDN:** may a full G1 pass alone open it, as you chose for the last study? **Recommended: yes.** It needs start times and addresses.
   Its columns have not been seen; if they are missing, there is no final test.

**Approval covers steps 0 to 2**, inside `context_g1_g8/` only. Not covered: downloads, commits, pushes, or edits to the paper, slides or gap list.

## 13. Review record

| Pass | Weakness found | Change made |
|---|---|---|
| 1 | "New idea" was not true: four host counts were tried before | Section 3 |
| 1 | HIKARI has no times | Left out openly, stop rule made stricter |
| 2 | CIC times are only to the minute | All networks rounded to the minute |
| 2 | Sealed flows would bias the counts | Others thinned alike; sealed flows stay closed |
| 3 | Lab attackers could be recognised by their counts | Section 6 |
| 3 | A flow's own minute could count later flows | Judged at the end of the minute, finished flows only |
| 4 | IoT-23 is too large to read whole | First 10 million flows per capture |
| 5 | "Sealed flows are not opened" was not exact | Wording corrected in section 5 |

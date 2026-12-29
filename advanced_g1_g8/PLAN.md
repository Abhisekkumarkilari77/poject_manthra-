# Advanced plan for G1 and G8 (isolated study)

Status: **APPROVED by the user on 28 December 2026, with both recommended choices of section 11. Steps 0 and 1 may run.**
It replaces the earlier draft `docs/G1_PLAN_C4_2000_LABELS.md`, which stays as it is.

Marks used below: **[V]** measured in this project. **[L]** reported in a paper. **[P]** proposed here, not tested.

---

## 1. Goal

| Gap | Claim to test | Pass mark |
|---|---|---|
| G1 | With at most 2,000 labelled flows of a new network, the detector catches enough attacks with few false alarms | recall >= 0.80, false alarms <= 0.05, macro-F1 above source-only, in **12 of 12** runs |
| G8 | A chosen set of inputs works better on a new network than all inputs | macro-F1 gain > 0.01 and 95% interval above zero, in **12 of 12** runs |

The marks are the old ones. The label count for G1 is new (it was 500), so this is a new, easier claim.

**No plan can promise that both gaps will be filled.** This one aims for the best fair chance and an early, cheap answer.

G2, G5, G6, G10 and G11 hold only for narrower claims. They are not reopened, because their tests are used up.

## 2. Where the project stands

| Finding | Status |
|---|---|
| 500 labels, balanced by true label, whole period: 11 of 12 runs pass. This way of picking needs the answers first | [V] c1, arm O0 |
| 500 labels in time order: at most 6 of 12 pass. UNSW to CIC recall is 0.32 (arm A3) | [V] c1 |
| In those A3 runs on CIC, 99% of scored attacks were of a type not labelled yet | [V] c1 |
| 500 random labels, five source networks: recall 0.76 ToN-IoT, 0.66 IoT-23, 0.44 5G-NIDD, 0.20 HIKARI | [V] c2 |
| HIKARI: labels alone did as well as labels plus sources | [V] c3 |
| Eight richer inputs gave no gain on HIKARI | [V] c3 |
| Chosen inputs against all: gain -0.094 to -0.003 (c1), -0.118 to -0.018 (c2), -0.005 (c3) | [V] |

**Already tried:** random forest, XGBoost, LightGBM, logistic regression, a neural network with a joint loss, DANN, CORAL,
MMD, per-network scaling, unusual-traffic scores, cautious thresholds, two labelling rounds, and seven criteria for choosing inputs.

**What limits G1:** few attacks among the labels, attack types never labelled, and a threshold set from few flows.
**Not known:** whether HIKARI's attacks can be separated at all with these inputs. Section 6, step 1 tests this first.

## 3. What the research says

Most papers were read as abstracts or search records only. Full texts must be read before they are cited in the paper.

| Topic | Finding [L] | Use here |
|---|---|---|
| Transfer between networks | Accuracy is mostly near chance across datasets ([Cantone 2024](https://consensus.app/papers/details/w:a82897c7-b284-4a65-9be3-abc88eb4af7d/?utm_source=claude_desktop)); no model generalised over all four datasets ([Layeghy 2023](https://consensus.app/papers/details/w:82fb9944-3969-44ad-9324-c776eb2cf015/?utm_source=claude_desktop)) | Use target labels; no zero-label claim |
| A few target labels | Fine-tuning on 5% target data recovered much of the loss ([TAN-IDS 2026](https://consensus.app/papers/details/w:66a4d810-4242-4e30-aa46-df930447c22e/?utm_source=claude_desktop)). 5% is far more than 2,000 flows here | Supports the direction, not the size |
| Small-table models | TabPFN beat other methods on tables up to 10,000 rows ([Hollmann 2025, Nature](https://consensus.app/papers/details/w:e55e6261-9c47-4e81-8556-ad155daec6c1/?utm_source=claude_desktop)). TabICLv2 is reported as better still, and is open ([Qu 2026, ICML](https://consensus.app/papers/details/w:9827d7b8-0037-4fd4-b03c-27c800429229/?utm_source=claude_desktop)) | Main new model |
| The same models on intrusion data | **Mixed.** TabICL led on CIC-IDS2017, but k-NN and random forest led on CIC-UNSW ([Garcia 2025](https://mdpi.com/2079-9292/14/19/3792)). No single method won everywhere ([Butt 2026](https://arxiv.org/pdf/2605.02519)) | Random forest stays as a full competitor |
| The same models under shift | All nine tested models got worse under shift ([Loza 2026](https://consensus.app/papers/details/w:4fb7215f-e717-4881-9253-e7ff4b51b5fd/?utm_source=claude_desktop)); trees keep the lead outside standard settings ([Kurashkin 2026](https://consensus.app/papers/details/w:71b04c99-e9d6-4f1a-9347-d8de357af80a/?utm_source=claude_desktop)) | Give the model **target** labels as its examples |
| Which flows to label | Random picking starts badly when attacks are rare ([ILAB, RAID 2017](https://cyber.gouv.fr/sites/default/files/2017/09/ilab_beaugnonchifflierbach_raid2017.pdf)). Density-aware picking helped rare attacks ([NetGuard 2026](https://consensus.app/papers/details/w:fd0beef4-f077-42ce-ac5c-480bab426e77/?utm_source=claude_desktop)) | Guided labelling, section 5.2 |
| Bias from guided labels | Picked data no longer follows the population ([Farquhar 2021, ICLR](https://arxiv.org/abs/2101.11665)) | Threshold set only from random flows |
| Balance | Balanced training data helped rare attacks more than extra rows ([de Curtò, IP&M](https://repositorio.comillas.edu/items/2a6ce349-c101-41fb-9de2-c60495348b3b/full)) | Seek attacks when labelling |
| Controlling false alarms | Exact threshold rule from ranked normal scores ([Tong 2018, Science Advances](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623)) | Section 5.5 |
| Combining source and target | Source data should count only as far as it agrees with the target ([Cai and Wei 2021, Annals of Statistics](https://arxiv.org/pdf/1906.02903)) | Residual transfer, section 5.3 |
| Choosing inputs | Low-drift inputs did not recover transfer ([Pillai 2026](https://consensus.app/papers/details/w:6512df20-f15e-486f-bd40-5f3a42ec74c3/?utm_source=claude_desktop)); SHAP-chosen inputs helped a little ([Kılıç 2026](https://consensus.app/papers/details/w:0075e50e-8213-4906-a051-211eaf18a5cf/?utm_source=claude_desktop)) | G8 is unlikely; see section 10 |
| Data quality | CIC-IDS2017 has labelling and flow errors ([Engelen 2021](https://lirias.kuleuven.be/retrieve/713070)) | Stated as a limit |

**Considered and left out**

| Method | Why |
|---|---|
| TabPFN 2.5 to 3.5 | Non-commercial licence and an account login. TabPFN 2 allows about 1,000 rows on a CPU |
| Very few-shot meta-learning papers (99% claims) | Mostly tested on CIC-IDS2017 and 2018, which are closely related. [A 2026 review](https://consensus.app/papers/details/w:167c09a5-604b-464a-b1fa-5d6c78140384/?utm_source=claude_desktop) notes missing settings and code |
| More domain-adversarial training | DANN, CORAL and MMD already missed the marks [V] |
| Made-up attack flows from a generator | Could invent traffic that does not exist; hard to check |
| Large networks | This computer has 4 cores, 16 GB memory and no graphics card |

## 4. Isolation rules

1. Everything new lives in `advanced_g1_g8/`. No other folder is written to.
2. It has **its own Python environment** inside that folder. The project's installed packages are not changed.
3. Existing data is opened read-only. Small helper functions are **copied** in, with the hash of the original noted.
4. No existing model is loaded, retrained or replaced. The dashboard is not touched.
5. SHA-256 of every project file outside the folder is taken before and after each step. Any difference stops the work.
6. Test files are named `check_*.py`, so the project's own test run does not pick them up.
7. A `.gitignore` inside the folder keeps data, models and the environment out of git.

```
advanced_g1_g8/
  PLAN.md            this file
  settings.json      every fixed choice, written before training
  .gitignore
  env/               separate Python environment      (not committed)
  data/              working copies, tables          (not committed)
  models/            downloaded weights and students (not committed)
  code/
    data.py          read-only access, sealed groups removed
    labelling.py     label broker, random and guided picking
    experts.py       the four detectors
    combine.py       stacking and the student model
    threshold.py     false alarm control
    inputs.py        G8 input choice
    run.py           steps, freeze, early stops
    report.py        tables, intervals, failure analysis
  checks/check_*.py  tests
  results/           per-run records and reports
```

**New dependencies (need your approval, step 2):** `tabicl` 2.2.1 (0.3 MB, BSD-3), its model file
`tabicl-classifier-v2-20260212.ckpt` (110 MB, BSD-3, no login), and CPU builds of PyTorch, scikit-learn, LightGBM,
pandas and SHAP inside the new environment. The model runs offline afterwards; no project data leaves the computer.

## 5. The proposed method [P]

```
 new network's flows (no labels)
        |
        v
 5.2 pick 2,000 flows to label ---> 600 random: threshold only
        |                      \--> 1,400 for training (400 random + 1,000 guided)
        v
 5.3 four detectors:  E1 TabICLv2, target examples
                      E2 TabICLv2, target + similar source examples
                      E3 source model + learned correction
                      E4 random forest, target only
        |
        v
 5.4 weighted mix ---> small fast "student" model scores all flows
        |
        v
 5.5 threshold with controlled false alarms ---> alarm / no alarm
```

### 5.1 Inputs
The 13 old inputs, for all six networks. The 8 richer ones exist for only three networks and gave no gain, so they are not used.
Never used: addresses, ports, times, file names.

### 5.2 Which flows are labelled
Labels are asked only in the 10% annotation lane. Lane flows are never scored. Whole flow groups stay on one side.

- **Threshold set C:** 600 random flows. Never used for training or choosing anything.
- **Start set:** 400 random flows.
- **Guided set:** 1,000 flows in 5 rounds of 200. After each round the detector is refitted. Each round picks:
  - 80 **uncertain** flows: score closest to the current threshold.
  - 80 **new-looking** flows: the flow with the largest distance to all labelled flows, one at a time,
    `x* = argmax_x min_{z in labelled} ||q(x) - q(z)||`, where `q` ranks each input within the network.
  - 40 **random** flows, as a safeguard.

  At most one flow per group is picked, and flows in the emptiest 1% of space are skipped, so labels are not wasted on odd single flows.

### 5.3 The four detectors
**E1, TabICLv2 on target examples.** No training: the labelled flows are given as examples and the model returns `p1(x)`.
Its weights were learned from synthetic tables, so it has not seen these datasets.

**E2, TabICLv2 with similar source examples.** Adds up to 2,000 source flows nearest to the target's unlabelled flows,
at most 400 per source network, plus one column saying "source" or "target".

**E3, source model with a correction.** A LightGBM model `f_S` is trained on the sources. A second small one learns only what must change:

`f(x) = a * f_S(x) + g(x)`, with `g` minimising `sum_i loss(y_i, a*f_S(x_i) + g(x_i)) + lambda*||g||^2` on target labels.

`a` is chosen from {0, 0.25, 0.5, 1} by inner folds. With `a = 0` the sources are ignored, which guards against harmful transfer.

**E4, random forest on target labels only.** 200 trees. This is the honest baseline and may win.

### 5.4 Mixing and the student
Weights are learned on out-of-fold scores (5 folds, whole groups together), never on set C:

`w = argmin_{w >= 0, sum w = 1}  logloss(sum_k w_k p_k) + 0.1*||w - 1/4||^2`

The second term pulls towards equal weights, because 1,400 labels are few.

TabICLv2 is likely too slow on this CPU for over a million flows. So the mix labels 20,000 **unlabelled lane flows** with
its scores, and a LightGBM **student** learns those scores plus the true labels. The student is the final detector: it is fast,
and SHAP works on it. TabPFN-2.5 uses the same idea of turning the large model into a small one [L].

### 5.5 Threshold with controlled false alarms
Let `n` be the normal flows in C and `s_(1) <= ... <= s_(n)` their student scores. Alarm when the score is above `s_(k)`, with the smallest `k` for which

`P( Binomial(n, 0.95) >= k ) <= delta`.

Then the true false alarm rate is above 5% with probability at most `delta`.

| Normal flows in C | Allowed above threshold, delta 0.05 | delta 0.005 |
|---|---|---|
| 300 | 8 | 5 |
| 546 | 18 (3.3%) | 14 (2.6%) |

**`delta = 0.005` is used.** With 0.05, twelve independent runs would all hold in only about 54% of cases; with 0.005, in about 94%.
The price is some recall. At least 104 normal flows are needed.

The guarantee assumes set C and the scored flows come from the same mix, one flow independent of another.
Near copies and changes over time break this, so the measured rate still decides.

## 6. Steps, in order

**Step 0. Lock.** Approval, plan hash, `settings.json`, file hashes of the whole project.

**Step 1. Is 80% reachable at all? (no download needed)** For 5G-NIDD, IoT-23, ToN-IoT and HIKARI, train a random forest and
LightGBM on **up to 40,000 labelled lane flows** and measure recall at 5% false alarms on other flow groups.
- This uses far more labels than allowed, so it is only a diagnosis, never a result.
- **Stop rule:** if two or more networks stay below 0.75, the study ends. With 2,000 labels, passing on 3 of 4 is then not realistic.

**Step 2. Install and measure speed.** After you approve the download: new environment, check the model file's hash, time E1 and E2.
If one seed on one network needs more than 2 hours, E2 is dropped first.

**Step 3. Build and check.** Code and checks (section 8). Everything runs first on made-up data.

**Step 4. Choose the method.** The four networks each take a turn as the new one, with the other five as sources. Seeds 11, 22, 42;
100,000 scored flows. Candidates: E4, E1, E3, and the full mix with its student. The best macro-F1 on its **worst** network wins;
within 0.005, the simpler one wins (order: E4, E3, E1, mix). E1 alone is also turned into a student, so every candidate can run in step 6.

**Step 5. Early stop and freeze.** G1 goes on only with mean recall >= 0.80 and false alarms <= 0.05 on **at least 3 of 4** networks.
G8 goes on only with a gain > 0.01 on at least 3 of 4. Each gap is judged on its own. Then code, settings and data are locked by hash.

**Step 6. Final development runs, once.** CIC and UNSW as the new network, seeds 11, 22, 42, 101, 202, 303 = 12 runs. CIC and UNSW are not used
in step 4 as new networks. The other five networks are the sources.

| Test | Labels |
|---|---|
| **T1, time order (main)** | 500 at the start, then 100 before each block of 100,000 flows, each one hour late. In all 2,000 on CIC, 1,700 on UNSW. 30% of every batch goes to set C |
| **T2, whole period** | 2,000 labels from anywhere in the period, picked as in 5.2 |

In T1 only finished, earlier flows may be used for anything, including the student's unlabelled flows.

**Step 7. Report**, pass or fail, with the failure analysis of section 9.

**Reading the G1 result:** T1 12 of 12 = met in development. Only T2 12 of 12 = met only when labels cover the whole period.
Neither = open. If fewer than 12 pass without near copies of labelled flows, it is a weak pass.

## 7. G8 part

1. Rank inputs by grouped permutation importance on out-of-fold target scores, averaged over 50 half-samples.
2. Keep inputs picked in at least 70% of the half-samples; sizes 4, 6, 8 and 10 are compared by inner folds. "Keep all" is also allowed.
3. Compare the chosen set with all 13 on the same labels, method, seed and flows.
4. Controls: five random sets of the same size, and the c2 direction rule.

If "keep all" is chosen, the gain is zero and that run fails.

## 8. Comparisons, statistics and checks

**Baselines on the same flows and labels:** source only; E4 with 500 random labels; E4 with 2,000 random labels; LightGBM; logistic regression.

**One change at a time (step 4 networks only):**

| Removed or changed | Question |
|---|---|
| Guided labels -> all random | Does guided picking help? |
| No sources (E1 + E4 only) | Do other networks help? |
| No E1 and E2 | Does the new model help? |
| Student -> full mix, on 20,000 flows | What does the student lose? |
| Old cautious threshold | What does the new threshold cost or gain? |
| 500, 1,000, 2,000 labels | How much does each label help? |

**Statistics**
- 95% intervals from 2,000 resamples of whole time blocks (step 6) or flow groups (step 4).
- Paired comparisons on the same flows. Holm correction over the six rows above.
- Four networks are too few for a claim about networks in general, so each is shown on its own.
- 12 of 12 passes shows a true pass rate of at least 78% (95%, one-sided, if runs were independent; they share data, so it is weaker).

**Checks that must pass before step 4:** no scored flow is labelled; set C never reaches training or mixing; no future flow or label in T1;
never more than 2,000 labels; no flow group on two sides; sealed groups never read; the target is never a source; the threshold rule matches
exact binomial values; same seed gives the same result; later steps refuse to run after a stop; project files unchanged.

## 9. If it fails

| Problem seen | How it is checked | What follows |
|---|---|---|
| 80% not reachable even with 40,000 labels | Step 1 | Stop. The inputs are the limit. Next study: new inputs measured alike on every network |
| Too few attacks among the labels | Attacks per round, by type | Report the label curve. No extra labels after seeing results |
| New attack types missed in T1 | Recall by type, seen and unseen | State it as a limit; T2 shows the difference |
| False alarms above 5% | By time block | The normal traffic changed; report where |
| TabICLv2 no better than random forest | Comparison table | Keep random forest and say so |
| Student loses much | Student against mix | Reported; no change after the freeze |
| Too slow | Step 2 | Drop E2, then use E1 with 1,000 examples |

After an early stop or after step 6, settings are **not** changed and tried again.

## 10. What to expect, honestly

- **G1: possible, not likely.** Going from 0.20 to 0.80 on HIKARI needs far more than a better model. T2 has a better chance than T1.
- **G8: unlikely.** The last three studies found no gain on average from choosing inputs. Of two recent papers, one found no gain [L] and one a small gain for
  random forest only [L]. A strong model probably ignores weak inputs already [P].
- **The most likely end is step 1 or step 5.** Both still give the paper something new: whether the inputs or the labels are the limit.

**A different G8 claim, only if you want it:** "At most 6 inputs do as well as all 13, within 0.01 macro-F1, in 12 of 12 runs." It has a better chance
and is useful, because fewer inputs are cheaper. But it is a **new claim** and would not fill the original G8. It must be chosen before step 4.

## 11. Decisions

**Decided by the user on 28 December 2026: 1 = yes, 2 = yes.** Decision 3 is still open.

1. **InSDN.** Even 12 of 12 is only development evidence. Today InSDN opens only if G1 **and** G8 pass. Should a G1 pass alone be enough?
   It must be decided before step 1. **Recommended: yes**, because G8 is unlikely to pass. InSDN could then not be used for G8 later.
2. **The extra G8 claim** of section 10: yes or no. **Recommended: yes**, reported apart from G8.
3. **The download** in step 2. It is asked again only if step 1 passes.

## 12. What approval covers

Steps 0 and 1, inside `advanced_g1_g8/` only. If step 1 passes, you are asked about the download, and then steps 2 to 7 run.
Not covered: any change outside the folder, an InSDN download, a commit, or edits to the paper, slides or gap list.

## 13. Review record

| Pass | Weakness found | Change made |
|---|---|---|
| 1 | The project could reach a dead end only after days of work | Step 1 moved first; it needs no download |
| 1 | The 11 of 12 result was read as support for random labels | Marked as picked by true label |
| 2 | With delta 0.05, twelve runs would fail by chance almost half the time | delta 0.005 |
| 2 | Guided labels would bias the threshold | Separate random set C |
| 3 | In time order, too few normal flows early for any threshold | 500 labels at the start |
| 3 | The new model may be too slow for a million flows | Student model and a speed check |
| 4 | Papers disagree on whether the new models beat trees here | Random forest can win; ties go to the simpler method |
| 4 | New packages could disturb the project | Separate environment |
| 5 | The papers on choosing inputs were summed up too strongly | Corrected in section 10 |
| 5 | G8 could stop G1 from reaching its final test | Gaps judged apart; InSDN question put to the user |

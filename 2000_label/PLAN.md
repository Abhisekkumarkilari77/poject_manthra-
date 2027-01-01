# Gaps G1 to G11 with 2,000 labels: Five-Phase Implementation Plan

Status: **draft, version 2. Only this plan exists; no code has been written or run.**

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:subagent-driven-development or superpowers:executing-plans, task by task.

**Goal:** train a detector that makes better use of 2,000 labelled flows, by also learning from unlabelled flows of CIC-IDS2017 and UNSW-NB15; measure all eleven gaps on that one model; then test it on the other networks.

**Architecture:** one folder, `2000_label/`, that reads the existing project and writes only inside itself. A small network learns the shape of traffic once from unlabelled flows (pretraining), is then fine-tuned with at most 2,000 labels, and is compared with a random forest given the same labels.

**Tech stack:** Python 3.11 (`py -3.11`), numpy, pandas, scikit-learn, LightGBM, PyTorch (CPU), pytest. Nothing to install.

## 1. The five phases

| Phase | Work | Gaps | Real labels opened | Ends with a stop to show you |
|---|---|---|---|---|
| 1 | Data, splits, label rules | G7 rules | none | run-time estimate |
| 2 | Label-efficient training on CIC and UNSW | G1 | CIC, UNSW selection part | the chosen recipe |
| 3 | Training for robustness and transfer | G4, G8, G9, G11 | same | the final model |
| 4 | Trust and operation gaps, then one report run | G2, G3, G5, G6, G10 | CIC, UNSW report part | the table for all 11 gaps |
| 5 | Test on the other networks and judge | all 11 | four test networks | the final report |

### Where the gaps stand now

These are results **without** a 2,000-label limit. Under the limit, every gap starts unmeasured.

| Gap | Subject | Now | What this plan changes |
|---|---|---|---|
| G1 | works on a new network | not filled | pretraining, self-training, threshold set on later labels |
| G2 | combined risk score | not filled | fusion fitted on the 2,000 labels |
| G3 | refuses when unsure | filled | same rule, new model |
| G4 | sensor errors | filled | sensor noise in training |
| G5 | explanations flag errors | not filled | measured on the new model, no training change |
| G6 | cheaper explanations | partly | same rule, new model |
| G7 | no leakage | filled | checked in code from phase 1 |
| G8 | features that transfer | partly | feature choice from source and labels |
| G9 | resists an attacker | filled | attack copies in training |
| G10 | retrain only when needed | partly | cheap retraining of the last layer |
| G11 | joint loss | not filled | joint loss during fine-tuning |

**A plan cannot promise that a gap fills.** G5 and G6 failed their last new-network test, and G1 passed 1 of 12 time-ordered runs. Every pass mark below is the earlier one.

## 2. Rules that hold in all phases

### Folder and branch

```text
2000_label/
├── PLAN.md  README.md  settings.json  publish.sh  .gitignore  .gitattributes
├── code/       paths, files, data, split, model, train, choose, robust, trust, marks, run
├── checks/     tests
├── data/       arrays and encoders (LOCAL ONLY)
├── labels/     which flows were labelled in each run (pushed)
└── results/    locks, run records, verdicts, report (pushed)
```

- All writes go below `2000_label/`, through `paths.out()`. Existing tables are read in place.
- Files here are committed **only to `2000-label`**, with `bash 2000_label/publish.sh "message"`. `main` ignores the folder (`.git/info/exclude`).
- Large data stays local: the repository is public and GitHub rejects files over 100 MB.
- Run from a checkout of `main`; the branch alone lacks the imported code.

### Splits: which flows may be used for what

Flows are ordered by start time (`minute*60`). A flow is finished at `(minute+1)*60`, plus 60 s on CIC.

| Part | Flows | Used for | Never used for |
|---|---|---|---|
| Warm-up | first `min(100000, n//10)` | pretraining (no labels), drift reference | scoring |
| Label lane | after warm-up, 10% of flow groups | the 2,000 labels, self-training | scoring |
| Selection | CIC and UNSW only, 30% of groups | choosing recipe and model | training, final marks |
| Report | the rest (60% on CIC and UNSW, 90% on test networks) | final marks, read once | any choice |

Labels may also come from lane-group flows inside the warm-up. HIKARI has no start times: 10% of its groups replace the warm-up, 10% form the lane, 80% are scored.

### Label arms

| Arm | Labels | Applies to |
|---|---|---|
| **T** | in time order: 200 one hour before the first batch, then 112 per batch, 16 batches; each arrives after 1 hour. **This arm decides** | all but HIKARI |
| **W** | random from the lane, whole period | all |
| **Z** | none from the judged network | cross and test runs |

At most **2,000 labels of the judged network per trained detector**, every retraining included. Choosing the recipe uses more labels of CIC and UNSW (the selection part). That is development, and the report says so.

### Runs (six seeds: 11, 22, 42, 101, 202, 303)

| Runs | Labels | Source | Number |
|---|---|---|---|
| Within: CIC, UNSW | 2,000 of the network | none | 12 |
| Cross: CIC to UNSW, UNSW to CIC | 2,000 of the target | the other, 1,000 per class | 12 |
| Test: 5G-NIDD, IoT-23, ToN-IoT, HIKARI | 2,000 of that network | CIC and UNSW, 1,000 per class each | 24 |

### Locks

All numbers (section 8) and pass marks are fixed in phase 1. Each phase builds its code on made-up labels, is locked by SHA-256 (`results/lock_N.json`), and only then reads real labels. Locked files are never edited; a later phase adds new files. No second version after the results.

### Global constraints

- CIC and UNSW sealed labels are never read; labels come from `final.dev_labels`.
- No threshold, model choice or feature choice uses a report flow's label.
- Pretraining, scaling and self-training never see a flow that will be scored.
- Addresses, ports and times are never model inputs.
- `PYTHONIOENCODING=utf-8`; at most 3 worker processes.
- InSDN stays sealed; opening it needs a separate yes.

### Review focus

1. Fewer than 104 normal labels, or no attack label: keep the last detector or raise no alarm, and record it. No crash, no default 0.5 cut.
2. A short recording where nothing is scored before the first label arrives: arm T is "not testable".
3. No wrong decision (AURC, AUROC undefined): recorded, counted as not passed.
4. A scored class is absent: the run does not pass.
5. A write outside the folder or a changed locked file: the step stops.

Each code task: write the test, see it fail, write the code, see it pass, publish. Tests: `py -3.11 -m pytest 2000_label/checks -q`.

## 3. Phase 1: data, splits and label rules

**Result:** all six networks load in one shape, every split is checked, no real label has been opened.

#### Task 1.1: folder, settings, snapshot
**Files:** `code/paths.py`, `code/files.py`, `settings.json`, `checks/test_paths.py`.
**Produces:** `out(*parts) -> Path` (else `ValueError`), `SETTINGS`, `files.py snapshot|compare` (copy of `context_g1_g8/code/files.py` that skips `2000_label`).
- [ ] Tests: `out("data","a.npz")` is inside; `out("..","x")` raises.
- [ ] Snapshot the project into `results/project_before.json`. Expected: 0 unreadable.

#### Task 1.2: data layer
**Files:** `code/data.py`, `checks/test_data.py`.
**Reads:** `context_g1_g8/data/{cic,unsw,iot23,toniot,nidd}.npz` (`p, plain, sender, receiver, minute, group, row`); `results/g1g8_v2/c2/data/shared/hikari_x.npy`, `hikari_y.npy`, `hikari_group.npy`; `label_choice_g1/code/run.py: labels(name, t)`; `src/xids/final.py: dev_labels, is_holdout`; `src/xids/features.py: features`.
**Produces:**
```python
@dataclass
class Net:
    name: str; x13: np.ndarray; counts: np.ndarray | None; p: np.ndarray | None
    y: np.ndarray; family: np.ndarray; group: np.ndarray
    sender: np.ndarray | None; minute: np.ndarray | None; row: np.ndarray
def load(name: str, fake: bool = False) -> Net
def inputs(net: Net, rows=None) -> np.ndarray     # 25 columns; 13 when counts is None
```
- [ ] Check that HIKARI's column order equals `features()` and whether primitives `p` can be rebuilt; write the answer in `README.md`.
- [ ] Tests: `test_fake_labels_open_no_label_file`, `test_sealed_rows_absent`, `test_inputs_width` (25, HIKARI 13), `test_counts_equal_saved_table`.

#### Task 1.3: splits and label files
**Files:** `code/split.py`, `checks/test_split.py`. **Reads:** `label_choice_g1/code/choose.py: random_choice`; `research/g1_g8_v2/engine.py: Broker`.
**Produces:**
```python
def parts(net: Net, seed: int) -> dict[str, np.ndarray]     # warmup, lane, selection, report
def labels_whole(net, parts, seed) -> np.ndarray
def labels_time(net, parts, seed) -> list[Step] | None      # Step(labelled, asked_at, arrived_at, selection, report)
def save_labels(net, seed, arm, step) -> Path               # labels/{net}_{seed}_{arm}.csv: row,asked_at,arrived_at,label,family
```
- [ ] Tests:
```python
def test_parts_do_not_share_groups():   lane, selection, report are disjoint by group
def test_warmup_never_scored():         not set(warmup) & set(selection | report)
def test_budget():                      every step has len(labelled) <= 2000
def test_arrival_order():               max(arrived_at) <= start of every scored flow in the step
def test_short_recording():             labels_time(ten_minute_net, ...) is None
def test_repeatable():                  same seed, same rows
```

#### Phase 1 done when
- [ ] Tests pass; splits of all six networks built on made-up labels; flows per part printed.
- [ ] `run.py trial 1` prints the expected run time of phases 2 to 5 on this computer. `run.py lock 1`. Publish. **Report the estimate and stop.**

## 4. Phase 2: label-efficient training on CIC and UNSW (G1)

**Result:** one recipe, chosen by a rule fixed in advance, that does the most with 2,000 labels.

#### Task 2.1: pretraining on unlabelled flows
**Files:** `code/model.py`, `checks/test_pretrain.py`.
**Produces:**
```python
class Encoder(torch.nn.Module)            # inputs -> 128 -> 128, SiLU
def pretrain(x: np.ndarray, seed: int, start: Encoder | None = None, epochs: int = 10) -> tuple[Encoder, Scaler]
```
Method: replace 30% of the inputs of each flow with values of the same column from random flows, and train the network to rebuild the original (AdamW, lr 0.002, batch 1024, MSE). Data: warm-up flows of CIC and of UNSW. **One encoder per seed, reused by every run** (6 in all; a 13-input copy for HIKARI). A test network continues it for 2 epochs on its own warm-up.
- [ ] Tests: rebuild error falls below the error of predicting column means; same seed gives the same weights; passing a scored row raises.

#### Task 2.2: fine-tuning, self-training, threshold
**Files:** `code/train.py`, `checks/test_train.py`.
**Produces:**
```python
def fine_tune(encoder, scaler, x, y, env, seed, extra_loss=None, augment=None) -> Fitted
def self_train(fitted, x_unlabelled, rounds=2) -> Fitted
class Fitted: probability(x); margin(x); threshold: float; oof: np.ndarray
def fit_forest(x, y, weight, seed) -> Fitted        # 200 trees, min_samples_leaf 2, class_weight balanced
def set_threshold(fit_function, x, y, order) -> float | None
```
Rules:
- Fine-tuning: a new output layer; 30 epochs; lr 0.0002 encoder, 0.002 output; batch 256; class-weighted loss. The target labels together weigh 5 times the source rows.
- Self-training: pseudo-label lane-group flows that have finished, only where the probability is above 0.99 or below 0.01, at most 5,000 per class per round, weight 0.3.
- **Threshold:** cut the labels into 4 time slices; for each later slice, train on the earlier ones and score it; set the cut with `engine.cautious_cut(normals, 0.005)` on those scores. This targets the known failure, false alarms of 6 to 8% on later traffic. HIKARI and arm W use 5 random folds. Fewer than 104 normals gives `None`.
- [ ] Tests:
```python
def test_too_few_normals():       threshold is None with 103 normal labels
def test_no_attack_labels():      within run raises no alarm
def test_separable_data():        recall >= 0.99 and false alarms <= 0.05
def test_made_up_labels():        abs(recall - false_alarms) < 0.03
def test_no_later_labels():       changing a later label leaves the scores of earlier slices unchanged
```

#### Task 2.3: choose the recipe
**Files:** `code/choose.py`, `checks/test_choose.py`.

| Recipe | Model |
|---|---|
| R1 | random forest, 2,000 labels (the comparator) |
| R2 | network without pretraining |
| R3 | pretrained network |
| R4 | R3 with self-training |
| R5 | average of the R1 and R4 probabilities |

**Rule, fixed now:** arm T, seeds 11, 22, 42, selection part. Score each recipe by its **worst** of the four settings (CIC, UNSW, CIC to UNSW, UNSW to CIC) in mean macro-F1. Highest wins; within 0.005 the one listed first wins.
**Produces:** `choose(records) -> str`, `results/recipe.json` with every score.
- [ ] Tests: ties go to the recipe listed first; a missing run raises; no report row is read.
- [ ] Label curve: recall and false alarms of R1 and the chosen recipe at 500, 1,000 and 2,000 labels, with training seconds. This is the evidence for "more efficient".

#### Phase 2 done when
- [ ] Code passes on made-up labels (recall within 0.03 of the false alarm rate), `run.py lock 2`, then `run.py choose`.
- [ ] Publish. **Show the recipe table and stop.** If R1 wins, the forest is the model and this is said plainly; G9 and G11 are still measured on the network.

## 5. Phase 3: training for robustness and transfer (G4, G8, G9, G11)

**Result:** the final model, fixed before any report flow is scored.

#### Task 3.1: G4, sensor errors
**Files:** `code/robust.py`, `checks/test_robust.py`.
Training: every second epoch, use inputs with duration changed up to 5% and packet loss up to 5% (`features.sensor_error`); the 12 counts stay unchanged.
Measure: duration 5% with loss 1% and 5%; share of changed decisions; macro-F1 drop.
**Mark:** every within run, forest and final model: changed <= 0.02 and drop <= 0.01.

#### Task 3.2: G9, attacker
Training: attack rows replaced by the hardest valid copy from a 12-step search (slow down, add or pad forward packets; `features.perturb`, `valid_change`), growing over the first half of training.
Measure: 2,000 detected attack flows (all, if fewer), the search of `final.attack` with 200 queries, counts held fixed.
**Mark:** every within run: recall after the strongest attack >= 0.70 and macro-F1 drop from the plain network <= 0.01.

#### Task 3.3: G11, joint loss
Training: plain (class loss), joint (class + 0.3 x spread of loss across environments), control (class loss with the rows and epochs of joint: 30 epochs, rows repeated twice). Environments: source and target in cross runs, four time slices of the labels in within runs.
**Mark:** mean over seeds: cross gain over plain >= 0.01, within loss <= 0.01, joint above control in both cross directions.

#### Task 3.4: G8, feature choice
Keep an input when `|AUC - 0.5| >= 0.10` in source rows and labelled rows, in the same direction. Fit a forest (100 trees) on the kept inputs and on all inputs.
**Mark:** every cross run: kept inputs above all inputs in macro-F1, 95% paired interval (1,000 draws) above zero. No input kept counts as a fail.

**Produces:** `sensor_augment(p, counts, rng)`, `attack_augment(net, p, y, counts, rng)`, `joint_loss(each_loss, env)`, `measure_g4`, `measure_g8`, `measure_g9`, `measure_g11`, each measure returning a dict of the numbers above.
- [ ] Tests: zero error changes no decision; every changed flow passes `valid_change`; attacked recall is never above clean recall; identical loss weights give zero gain; a planted agreeing input is kept and a reversed one dropped.

#### Task 3.5: fix the final model
**Rule:** the final model is the chosen recipe with sensor noise and attack copies **if** its selection-part macro-F1 is within 0.01 of the recipe in all four settings; otherwise the recipe stays and the robust model is reported beside it. Write `results/final_model.json`.

#### Phase 3 done when
- [ ] Tests pass on made-up labels, `run.py lock 3`, then `run.py robust`. Publish. **Report the final model and stop.**

## 6. Phase 4: trust and operation (G2, G3, G5, G6, G10), then the CIC and UNSW report

**Result:** every gap has a verdict on CIC and UNSW, from flows never used for a choice.

All are measured on the final model and on the forest.

#### Task 4.1: G2, G3, G5
**Files:** `code/trust.py`, `checks/test_trust.py`.
**Reads:** `src/xids/risk.py: RiskModel(detector, committee, reference, neighbours, seed)` then `.anchor(x)`, `fit_fusion`, `aurc`, `fit_policy(risk, y, h, cfg)`; `src/xids/final.py: error_signals, auroc`.
- **G2:** uncertainty, novelty (5 nearest labels) and disagreement of a committee (logistic regression, tree, LightGBM on the same labels), fused with weights fitted on out-of-fold errors. **Mark:** per detector, AURC lower than the best single signal with the 95% interval (200 draws) below zero in at least 18 of the 24 runs.
- **G3:** acceptance threshold from the labels (`fit_policy`, confidence 0.95); refuse the run if none exists or more than 10% of scored flows are more novel than the 95th percentile of the labels. **Mark:** per detector, no accepted run has misses > 0.10 or false alarms > 0.05; at least 10 of 12 within runs accepted with coverage >= 0.5.
- **G5:** 500 scored flows; SHAP strength and probability entropy; flag threshold at the 85th percentile among correctly classified labels. **Mark:** both detectors, within, mean over seeds: AUROC >= 0.80, wrong flagged >= 0.80, correct flagged <= 0.20. Judged twice: SHAP (original claim) and entropy (narrower).
- [ ] Tests: a perfect risk score has lower AURC than a random one; no wrong decision gives NaN and no pass; shuffling scored labels changes no threshold.

#### Task 4.2: G6 and G10
**Files:** `code/trust.py`, `checks/test_operation.py`.
- **G6:** explain only alerts and flows above the 0.8 quantile of label risk; time against explaining all 2,000 flows, 3 repeats, risk scoring included. **Mark:** per detector, every within run: time saved >= 0.5 and wrong decisions explained >= 0.8.
- **G10:** replay arm T: retrain every batch, only after an alarm (PSI above 0.2 against the warm-up, or ADWIN on new label errors; `src/xids/drift.py`), never, every second batch. The network retrains its output layer only. **Mark:** both detectors and datasets: macro-F1 within 0.01 of "every" and alarms in at most half the batches. **Weak** if "never" or "every second" passes too.
- [ ] Tests: explaining everything saves 0; identical batches raise no alarm; a planted shift raises one; labels used never exceed 2,000.

#### Task 4.3: G1, G7, pass marks, report run
**Files:** `code/marks.py`, `code/run.py`, `checks/test_marks.py`.
- **G1 mark:** every cross run: recall >= 0.80, false alarms <= 0.05, macro-F1 above arm Z. **Weak** if it fails without near copies of labelled flows, or a rule that only remembers attacking hosts (`context_g1_g8/code/reach.py: name_tag`) also reaches recall 0.80.
- **G7 mark:** zero shared groups, zero labels used before arrival, zero scored flows in pretraining or self-training, all hashes match, all counts recompute from saved alarms.
- `marks.g1(runs) ... g11(runs) -> dict(passed, weak, count, needed)`, each asserting it got exactly the runs it names; `verdict(passed_T, passed_W) -> str`.
- [ ] Tests: one at-the-limit case per gap (G1: 0.80 and 0.05 pass, 0.7999 or 0.0501 fail; G2: 18 passes, 17 fails).

**Verdicts:** `Filled` (holds in arm T), `Filled, whole period only` (fails in T, holds in W), `Not filled`.

#### Phase 4 done when
- [ ] `run.py lock 4`, then `run.py report`: 24 runs on the report part, once. Recount G1 and G7 with separate code.
- [ ] Publish. **Show the table for all 11 gaps and stop before testing.**

## 7. Phase 5: test on the other networks and judge

**Result:** how far each gap holds outside CIC and UNSW.

- [ ] `run.py lock 5`, then `run.py test`: 24 runs on 5G-NIDD, IoT-23, ToN-IoT, HIKARI-2021. Every gap, also those that failed. Nothing is retuned.
- [ ] On a test network each mark, also the "within" ones, applies to its 6 runs with the same share (G2 and G3: 5 of 6). **Confirmed:** the mark holds on 3 of 4 networks (arm T: 2 of 3). G4 and G9 skip HIKARI if it has no primitives.
- [ ] `run.py judge`: `results/verdict.json` and `results/REPORT.md` with each gap's CIC and UNSW verdict, networks confirmed, every failed run and the limits.
- [ ] `files.py compare`: nothing outside `2000_label/` changed. Publish.
- [ ] Changes to `RESEARCH_GAPS.md`, the dashboard or the paper are a separate decision.

## 8. Settings (`2000_label/settings.json`)

```json
{"seeds": [11, 22, 42, 101, 202, 303], "choose_seeds": [11, 22, 42], "labels": 2000, "curve": [500, 1000, 2000],
 "source_per_class": 1000, "label_weight": 5, "workers": 3,
 "delay_s": 3600, "first_batch": 200, "batch": 112, "batches": 16, "warmup_share": 0.1, "warmup_max": 100000,
 "lane_share": 0.1, "selection_share": 0.3,
 "encoder": {"hidden": 128, "corrupt": 0.3, "epochs": 10, "continue_epochs": 2, "batch": 1024, "lr": 0.002},
 "fine_tune": {"epochs": 30, "batch": 256, "lr_encoder": 0.0002, "lr_head": 0.002},
 "self_train": {"rounds": 2, "high": 0.99, "low": 0.01, "per_class": 5000, "weight": 0.3},
 "threshold": {"slices": 4, "folds": 5, "error": 0.005, "fewest_normals": 104}, "tie": 0.005,
 "g1": {"recall": 0.80, "false_alarms": 0.05},
 "g2": {"needed": 18, "per_network": 5, "neighbours": 5, "bootstrap": 200},
 "g3": {"miss": 0.10, "false_alarm": 0.05, "coverage": 0.5, "confidence": 0.95, "accepted": 10, "novelty_quantile": 0.95, "novel_share": 0.10},
 "g4": {"timing": 0.05, "loss": [0.01, 0.05], "changed": 0.02, "f1_drop": 0.01},
 "g5": {"flows": 500, "auroc": 0.80, "wrong": 0.80, "correct": 0.20, "percentile": 85},
 "g6": {"flows": 2000, "repeats": 3, "trigger_quantile": 0.8, "time_saved": 0.5, "errors_explained": 0.8},
 "g8": {"agreement_min": 0.10, "trees": 100, "bootstrap": 1000},
 "g9": {"flows": 2000, "queries": 200, "search": 12, "recall_after": 0.70, "f1_drop": 0.01},
 "g10": {"f1_gap": 0.01, "alarm_share": 0.5, "psi": 0.2, "adwin_delta": 0.002},
 "g11": {"joint_weight": 0.3, "cross_gain": 0.01, "within_loss": 0.01, "epochs": 30, "repeat": 2},
 "networks_needed": 3, "networks_needed_time": 2}
```

## 9. Limits

- CIC, UNSW and the four test networks were all used before. This is development and repeat evidence, not an independent test.
- The recipe was designed knowing earlier failures, the time-order false alarms among them.
- All models use 25 inputs (13 on HIKARI). The 12 counts are held fixed in G4 and G9, which favours the model.
- CIC attacks come mostly from one sender, so host counts help more there than in real use.
- One hour of delay, the 10% lane and 16 batches are assumptions.
- Pretraining uses unlabelled traffic of the judged network's warm-up, so arm Z means "no target labels", not "no target traffic".

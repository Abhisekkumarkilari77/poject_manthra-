# Gaps G1 to G11 with 2,000 labels: Detailed Implementation Plan

Status: **draft. Only this plan exists; no code has been written or run.**

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:subagent-driven-development or superpowers:executing-plans, task by task.

**Goal:** measure all eleven gaps for a detector that gets at most 2,000 labelled flows of the network it is judged on. Form the results on CIC-IDS2017 and UNSW-NB15, freeze them, then test once on the other networks.

**Architecture:** one folder, `2000_label/`, that reads the existing project and writes only inside itself. One data layer gives every network the same shape, one detector interface serves forest and network models, and one pure function per gap applies its pass mark.

**Tech stack:** Python 3.11 (`py -3.11`), numpy, pandas, scikit-learn, LightGBM, PyTorch (CPU), pytest.

## 1. Choices to check

| # | Choice | The other way |
|---|---|---|
| 1 | The 2,000 labels come from the **network being judged** | 2,000 labels only from CIC and UNSW |
| 2 | Source data is **CIC and UNSW only**, each 1,000 normal and 1,000 attack flows | Earlier studies mixed in four networks |
| 3 | **Time order decides**: a label arrives one hour after it is asked. Labels from the whole period are shown beside it | Whole period decides (easier, weaker) |
| 4 | Pass marks are the **earlier ones** | |
| 5 | G1 uses 25 inputs (13 + 12 traffic counts); G2 to G11 use the **13 shared inputs** | |
| 6 | InSDN stays sealed | Needs a separate yes |

**What to expect.** In time order, G1 passed 1 of 12 runs before (`time_order_g1/`), with more source networks than here, so a G1 pass is unlikely. All networks here were used before: every result is development or repeat evidence, not an independent test.

## 2. Folder, data and branch rules

### Folder

```text
2000_label/
├── PLAN.md             this plan
├── README.md           what is here and how to run it
├── settings.json       every number in this plan
├── publish.sh          commits this folder to branch 2000-label and pushes it
├── .gitignore          data/ and caches stay local
├── .gitattributes      * -text, so locked files never change
├── code/               paths, data, detect, marks, measure_*, run, files
├── checks/             tests
├── data/               built arrays (LOCAL ONLY)
├── labels/             which 2,000 flows were labelled in each run (pushed)
└── results/            lock, run records, verdicts, report (pushed)
```

### What goes where

| File | Content | Size | Pushed |
|---|---|---|---|
| `data/source_{network}_{seed}.npz` | 13 inputs, 6 primitives, label of 3,000 source flows | small | no |
| `data/stream_{network}.npz` | a network's inputs and labels in time order | large | no |
| `data/alarms_{network}_{seed}_{arm}.npz` | scores of every scored flow | large | no |
| `labels/{network}_{seed}_{arm}.csv` | `row, asked_at, arrived_at, label, family`, at most 2,000 lines | about 100 KB | yes |
| `results/run_{network}_{seed}.json` | every count and measure of one run | small | yes |
| `results/lock.json`, `verdict.json`, `REPORT.md` | hashes, verdicts, report | small | yes |

Nothing outside `2000_label/` is created, changed or moved. Existing tables are **read** where they are, not copied. The earlier studies (`advanced_g1_g8/`, `label_choice_g1/`, `time_order_g1/`) stay where they are, because their locks use those paths.

Large data stays local: GitHub rejects files over 100 MB, the repository is public, and the arrays are built from third-party datasets.

### Branch

- Files from this folder are committed **only to `2000-label`**, never to `main`.
- `2000_label/` is listed in `.git/info/exclude`, so a `git add` on `main` does not pick it up.
- `bash 2000_label/publish.sh "message"` builds the commit on top of `origin/2000-label` with a temporary index, so the checked-out branch and its staged files are untouched.
- The `2000-label` branch does not hold the later code this folder imports. **Run it from a checkout of `main`**, after `git restore --source=origin/2000-label --worktree 2000_label` if the folder is missing.

## 3. Networks, runs and arms

| Role | Network | Flows | Start times | 12 counts |
|---|---|---|---|---|
| Form | CIC-IDS2017, open groups | 1,690,543 | yes | yes |
| Form | UNSW-NB15, open groups | 1,322,922 | yes | yes |
| Test | 5G-NIDD | 220,578 | yes | yes |
| Test | IoT-23 sample | 166,329 | yes | yes |
| Test | ToN-IoT | 304,686 | yes | yes |
| Test | HIKARI-2021 | 429,964 | **no** | no |

Seeds: 11, 22, 42, 101, 202, 303.

| Runs | Target labels | Source | Number |
|---|---|---|---|
| Within: CIC, UNSW | 2,000 | none | 12 |
| Cross: CIC to UNSW, UNSW to CIC | 2,000 of the target | the other one | 12 |
| Test: each of four networks | 2,000 of that network | CIC and UNSW | 24 |

| Arm | Labels | Runs where it applies |
|---|---|---|
| **T** | in time order, decides | all except HIKARI |
| **W** | random, from the whole period | all |
| **Z** | none, source only | cross and test |

Detectors: **forest** (random forest, 200 trees) is the baseline; **net** (`JointNet` / `TunedNet` of `src/xids`) is the proposed one.

**Order of one run:** load the network -> split into label lane and scored flows -> draw labels -> fit detectors -> set thresholds from labels -> score -> save alarms -> measure each gap -> write the record. Labels of scored flows are read only in the measuring step.

## 4. The eleven gaps

Each gap has: what is done, what is recorded, and the pass mark. "Cross" is the 12 cross runs, "within" the 12 within runs.

### G1: works on a new network
1. Fit the forest on 25 inputs with source and arrived labels; refit after each batch of labels.
2. Score each batch with the newest detector. Also run 13 inputs, and arm Z.
3. Record tp, fp, tn, fn; the same without near copies of labelled flows; recall on attack types already labelled and not yet labelled; the best recall of a rule that only remembers attacking hosts.
- **Mark:** every cross run: recall >= 0.80, false alarms <= 0.05, macro-F1 above arm Z.
- **Weak** if it fails without near copies, or the host rule also reaches recall 0.80 in every run.

### G2: a combined risk score beats the best single one
1. For each detector compute uncertainty, novelty (5 nearest labelled flows) and disagreement with a committee (logistic regression, decision tree, LightGBM on the same labels).
2. Fit non-negative fusion weights and pick the best single signal, both from out-of-fold errors on the labels.
3. On scored flows compute AURC for both and a 200-draw bootstrap interval of the difference.
- **Mark:** per detector, over the 12 within and 12 cross runs: interval wholly below zero in at least 18.

### G3: refuses when it cannot keep its limits
1. Fit the acceptance threshold on the fused risk of the labelled flows (`fit_policy`, confidence 0.95).
2. Refuse the whole run if no threshold exists, or more than 10% of unlabelled scored flows are more novel than the 95th percentile of the labels.
3. Record accepted or refused, coverage, miss rate and false alarm rate of accepted flows.
- **Mark:** per detector: no accepted run has misses > 0.10 or false alarms > 0.05; at least 10 of 12 within runs accepted with coverage >= 0.5.

### G4: survives sensor errors
1. Change duration by up to 5%; drop 1% and 5% of packets with their bytes; apply both together.
2. Rebuild the 13 inputs and score with the same detector and threshold.
3. Record the share of changed decisions and the macro-F1 drop.
- **Mark:** per model, all within runs, every condition: changed <= 0.02 and drop <= 0.01.
- HIKARI has no primitives unless task 1 can rebuild them; then G4 and G9 use three test networks.

### G5: explanations flag wrong decisions
1. Take 500 scored flows; compute SHAP values of the detector margin and the entropy of its probability.
2. Set each flag threshold at the 85th percentile of that signal among correctly classified labelled flows.
3. Record AUROC, share of wrong decisions flagged, share of correct ones flagged.
- **Mark:** both detectors, within, mean over seeds: AUROC >= 0.80, wrong >= 0.80, correct <= 0.20. Judged twice: SHAP strength (the original claim) and entropy (narrower).

### G6: explanations at half the cost
1. Explain only alerts and flows above the 0.8 quantile of source or label risk.
2. Time it against explaining all 2,000 flows, 3 repeats, risk scoring included.
- **Mark:** per detector, every within run: time saved >= 0.5 and wrong decisions explained >= 0.8.

### G7: no leakage
1. Check that no flow group is both in the label lane and scored, and that every label arrived before the flows it was used for.
2. Check all locked hashes and recompute every count from the saved alarms with separate code.
- **Mark:** zero violations in all runs.

### G8: features that transfer
1. Keep a feature when `|AUC - 0.5| >= 0.10` with the same direction in source flows and labelled flows.
2. Fit on the kept features and on all 13; compare macro-F1 on scored flows with a 1,000-draw paired bootstrap.
- **Mark:** every cross run: chosen features above all 13, interval above zero. No feature kept counts as a fail.

### G9: resists an attacker
1. Fit the net without and with adversarial training.
2. Attack 2,000 detected attack flows with the search of `final.attack` (slow down, add or pad forward packets only).
3. Record recall before and after, and macro-F1 on clean flows.
- **Mark:** every within run: recall after the strongest attack >= 0.70 and macro-F1 loss <= 0.01.

### G10: retrain only after an alarm
1. Replay arm T four ways: retrain on every batch, only after a drift alarm, never, every second batch.
2. Alarm: PSI of the batch against the warm-up above 0.2, or ADWIN on the errors of newly arrived labels.
3. Record macro-F1, share of batches with an alarm, labels used.
- **Mark:** both models, both datasets: macro-F1 gap to "every" <= 0.01 and alarm share <= 0.5.
- **Weak** if "never" or "every second" passes the same mark.

### G11: a joint loss helps
1. Fit `net` (weights [1,0,0,0]), `net_joint` ([1,0.3,0,0]) and `net_control` (no extra loss, same flows and epochs as joint), 30 epochs, repeat 2.
2. Compare macro-F1 within and across.
- **Mark:** mean over seeds: cross gain >= 0.01, within loss <= 0.01, joint above control in both cross directions.

### Verdicts

`Filled`: the mark holds in arm T. `Filled, whole period only`: fails in T, holds in W. `Not filled`: both fail. G7 has no arms.

On a **test network** every mark, also the "within" ones, applies to that network's 6 runs with the same share (G2: 5 of 6; G3: 5 of 6). A gap is **confirmed** when it holds on at least 3 of 4 networks (arm T: 2 of 3).

## Global Constraints

- All writes go below `2000_label/`, through `paths.out()`.
- CIC and UNSW sealed labels are never read; labels come from `final.dev_labels`.
- At most 2,000 target labels in any run, every retraining included.
- No threshold, model choice or feature choice uses a scored flow's label.
- Addresses, ports and times are never model inputs.
- Rules, code, settings and input data are locked by SHA-256 before the first real label is opened. No second version after the results.
- `PYTHONIOENCODING=utf-8`; at most 3 worker processes.
- Commits end with `Co-Authored-By: Claude Sonnet 5.6 <noreply@anthropic.com>` and go to `2000-label` only.

## Review Focus

1. No attack label, or fewer than 104 normal labels, in a batch: keep the last detector or raise no alarm and record it. No crash, no default 0.5 cut.
2. A short recording where nothing is scored before the first label arrives: arm T is marked "not testable".
3. No wrong decision in a run (AURC, AUROC undefined): recorded as undefined, counted as not passed.
4. A scored class is absent: the run does not pass.
5. A write outside `2000_label/`, or a changed locked file: the step stops.

## 5. Settings (`2000_label/settings.json`)

```json
{"seeds": [11, 22, 42, 101, 202, 303], "form": ["cic", "unsw"], "test": ["nidd", "iot23", "toniot", "hikari"],
 "labels": 2000, "source_per_class": 1000, "source_check_normals": 1000, "label_weight": 5, "folds": 5, "trees": 200, "workers": 3,
 "delay_s": 3600, "first_batch": 200, "batch": 112, "batches": 16, "warmup_share": 0.1, "warmup_max": 100000, "lane_share": 0.1,
 "fewest_normals": 104, "threshold_error": 0.005, "source_only_false_alarms": 0.04, "bootstrap": 1000,
 "networks_needed": 3, "networks_needed_time": 2,
 "g1": {"recall": 0.80, "false_alarms": 0.05},
 "g2": {"needed": 18, "of": 24, "needed_per_network": 5, "neighbours": 5, "bootstrap": 200},
 "g3": {"miss": 0.10, "false_alarm": 0.05, "coverage": 0.5, "confidence": 0.95, "accepted": 10, "of": 12, "novelty_quantile": 0.95, "novel_share": 0.10},
 "g4": {"timing": 0.05, "loss": [0.01, 0.05], "changed": 0.02, "f1_drop": 0.01},
 "g5": {"flows": 500, "auroc": 0.80, "wrong": 0.80, "correct": 0.20, "percentile": 85},
 "g6": {"flows": 2000, "repeats": 3, "trigger_quantile": 0.8, "time_saved": 0.5, "errors_explained": 0.8},
 "g8": {"agreement_min": 0.10},
 "g9": {"flows": 2000, "recall_after": 0.70, "f1_loss": 0.01},
 "g10": {"f1_gap": 0.01, "alarm_share": 0.5, "psi": 0.2, "adwin_delta": 0.002},
 "g11": {"cross_gain": 0.01, "within_loss": 0.01, "repeat": 2, "epochs": 30}}
```

## 6. Tasks

Each code task: write the test, run it and see it fail, write the code, see it pass, then publish. Test command: `py -3.11 -m pytest 2000_label/checks -q`. Publish command: `bash 2000_label/publish.sh "<message>"`.

### Stage A: build (no real label opened)

#### Task 0: Folder, paths, snapshot
**Files:** `code/paths.py`, `code/files.py`, `settings.json`, `checks/conftest.py`, `checks/test_paths.py`.
**Produces:** `out(*parts) -> Path` (inside the folder, else `ValueError`); `SETTINGS: dict`; `files.py snapshot|compare`, a copy of `context_g1_g8/code/files.py` that skips `2000_label`.
- [ ] Test: `out("data","a.npz")` is inside; `pytest.raises(ValueError)` for `out("..","x")`.
- [ ] `py -3.11 2000_label/code/files.py snapshot 2000_label/results/project_before.json` -> "0 unreadable".

#### Task 1: Data layer
**Files:** `code/data.py`, `checks/test_data.py`.
**Reads:** `context_g1_g8/data/{cic,unsw,iot23,toniot,nidd}.npz` (keys `p, plain, sender, receiver, minute, group, row`); `results/g1g8_v2/c2/data/shared/hikari_x.npy`, `hikari_y.npy`, `hikari_group.npy`; `label_choice_g1/code/run.py: labels(name, t)`; `src/xids/final.py: dev_labels, is_holdout`.
**Produces:**
```python
@dataclass
class Net:
    name: str; x13: np.ndarray; counts: np.ndarray | None; p: np.ndarray | None
    y: np.ndarray; family: np.ndarray; group: np.ndarray
    sender: np.ndarray | None; minute: np.ndarray | None; row: np.ndarray
def load(name: str, fake: bool = False) -> Net
def inputs(net: Net, width: int) -> np.ndarray              # 13 or 25
def source_sample(names: list[str], seed: int) -> Source    # x13, p, y, env, check_normals
```
- [ ] Check first that HIKARI's column order equals `features()` (`research/g1_g8_c2/data.py`) and whether `p` can be rebuilt. Write the answer in `README.md`.
- [ ] Tests:
```python
def test_fake_labels_open_no_label_file(monkeypatch): ...
def test_sealed_rows_absent():      assert not final.is_holdout("cic")[load("cic", fake=True).row].any()
def test_width():                   assert inputs(net, 13).shape[1] == 13 and inputs(net, 25).shape[1] == 25
def test_source_sample_balance():   assert (s.y == 1).sum() == (s.y == 0).sum() == 1000 * len(names)
def test_hikari_has_no_counts():    assert load("hikari", fake=True).counts is None
```

#### Task 2: Label splits and label files
**Files:** `code/data.py`, `checks/test_split.py`.
**Reads:** `label_choice_g1/code/choose.py: halves(sender, minute, group, seed), random_choice(pool, budget, seed)`; `research/g1_g8_v2/engine.py: Broker`.
**Produces:**
```python
def split_whole(net, seed) -> tuple[np.ndarray, np.ndarray]     # labelled, scored
def split_time(net, seed) -> list[Step] | None                  # Step(labelled, scored, asked_at, arrived_at); None: not testable
def save_labels(net, seed, arm, rows, asked_at, arrived_at) -> Path     # labels/{network}_{seed}_{arm}.csv
```
Rules: start = `minute*60`; a flow is finished at `(minute+1)*60`, plus 60 s on CIC. Warm-up `min(100000, n//10)` flows, then 16 equal batches. 200 labels asked one hour before the first batch, then 112 per batch. Labels come only from a 10% lane of flow groups; lane flows are never scored. HIKARI: split by `group` alone.
- [ ] Tests:
```python
def test_budget():            every step has len(labelled) <= 2000
def test_disjoint_groups():   assert not set(net.group[labelled]) & set(net.group[scored])
def test_arrival_order():     assert max(arrived_at) <= start[step.scored].min()
def test_short_recording():   assert split_time(ten_minute_net, 11) is None
def test_label_file():        columns row,asked_at,arrived_at,label,family and at most 2000 lines
def test_repeatable():        same seed gives the same rows
```

#### Task 3: Detectors and thresholds
**Files:** `code/detect.py`, `checks/test_detect.py`.
**Reads:** `engine.cautious_cut(normal_scores, alpha)`; `src/xids/robust.py: TunedNet(cfg, weights, seed, strength=5.0, ...).fit(primitives, y, environment)`; network settings of `configs/xids_final.yaml`.
**Produces:**
```python
@dataclass
class Fitted:
    threshold: float
    oof: np.ndarray                                        # out-of-fold probability of each labelled flow
    def probability(self, x: np.ndarray) -> np.ndarray     # x: 13 or 25 inputs
    def margin(self, x: np.ndarray) -> np.ndarray          # log odds, as src/xids/models.py: Detector
def fit(net, rows, source, kind: str, width: int, seed: int) -> Fitted | None
# kind: "forest" (13 or 25) or "net", "net_adv", "net_joint", "net_control" (13, fitted on primitives)
```
Rules: target labels together weigh 5 times the source flows (forest: sample weight; net: repeated rows). Threshold = `cautious_cut(oof[y == 0], 0.005)`; `None` with fewer than 104 normal labels. Network environments: 0 CIC, 1 UNSW, 2 target labels. Arm Z: 96th percentile of source check normals.
- [ ] Tests:
```python
def test_too_few_normals():       fit with 103 normal labels returns None
def test_no_attack_labels():      within run, no alarm at all
def test_separable_data():        recall >= 0.99 and false alarms <= 0.05
def test_made_up_labels():        abs(recall - false_alarms) < 0.03
def test_repeatable():            np.allclose(a.probability(x), b.probability(x), atol=1e-12)
```

#### Task 4: Pass marks
**Files:** `code/marks.py`, `checks/test_marks.py`.
**Produces:** `g1(runs) ... g11(runs) -> dict(passed: bool, weak: bool | None, count: int, needed: int)`; `verdict(passed_T: bool | None, passed_W: bool) -> str`. Each asserts it got exactly the runs its mark names.
- [ ] Tests:
```python
def test_g1_edge():       recall 0.80 and false alarms 0.05 pass; 0.7999 or 0.0501 fail
def test_g1_needs_12():   pytest.raises(AssertionError) for 11 runs
def test_g2_count():      18 of 24 passes, 17 fails
def test_verdicts():      (True,True) "Filled"; (False,True) and (None,True) "Filled, whole period only"; (False,False) "Not filled"
def test_undefined():     NaN AUROC or AURC does not pass
def test_absent_class():  does not pass
```
Add one limit test like `test_g1_edge` for each of G3 to G11, using the numbers of section 5.

#### Task 5: G1 and G8
**Files:** `code/measure_change.py`, `checks/test_g1_g8.py`. **Reads:** `context_g1_g8/code/reach.py: name_tag, best_recall`.
**Produces:** `measure_g1(...) -> dict`, `choose_features(x_source, y_source, x_lab, y_lab) -> list[int]`, `measure_g8(...) -> dict(f1_chosen, f1_all, ci_low, ci_high)`.
- [ ] Tests: a planted agreeing feature is kept, a reversed one dropped; counts add up to the scored flows; the host rule at 0.80 marks the run weak.

#### Task 6: G2, G3, G5
**Files:** `code/measure_risk.py`, `checks/test_risk.py`.
**Reads:** `src/xids/risk.py: RiskModel(detector, committee, reference, neighbours, seed)` then `.anchor(x)`, `fit_fusion`, `aurc`, `fit_policy(risk, y, h, cfg)`; `src/xids/final.py: error_signals(d, committee, background, novelty, x, seed), auroc`.
**Produces:** `measure_g2(...) -> dict(diff, ci_low, ci_high, best_single)`, `measure_g3(...) -> dict(accepted, coverage, miss, false_alarm)`, `measure_g5(...) -> dict` for SHAP and entropy.
- [ ] Tests: a perfect risk score has lower AURC than a random one; no wrong decision gives NaN and no pass; shuffled scored labels change no threshold.

#### Task 7: G4 and G9
**Files:** `code/measure_change.py`, `checks/test_g4_g9.py`.
**Reads:** `src/xids/features.py: features, sensor_error, valid_change`; `src/xids/final.py: robust_recall(d, p, seed)`.
**Produces:** `measure_g4(...) -> dict(changed, f1_drop)` per condition; `measure_g9(...) -> dict(recall_clean, recall_attacked, f1_loss)`.
- [ ] Tests: zero error changes nothing; attacked recall is never above clean recall; every changed flow passes `valid_change`.

#### Task 8: G6 and G7
**Files:** `code/measure_risk.py`, `checks/test_g6_g7.py`.
**Produces:** `measure_g6(...) -> dict(time_saved, errors_explained)`, `measure_g7(run) -> dict(shared_groups, early_labels, bad_hashes, unmatched_counts)`.
- [ ] Tests: explaining everything saves 0; a planted shared group, early label and edited file are each counted once.

#### Task 9: G10
**Files:** `code/measure_change.py`, `checks/test_g10.py`. **Reads:** `src/xids/drift.py: input_change, Adwin`.
**Produces:** `replay(net, steps, source, policy, seed) -> dict(macro_f1, alarm_share, labels_used)`, policy in `every, alarm, never, second`.
- [ ] Tests: identical batches raise no alarm; a planted shift raises one; `labels_used <= 2000`; `never` keeps the first detector.

#### Task 10: G11
**Files:** `code/measure_change.py`, `checks/test_g11.py`.
**Produces:** `measure_g11(...) -> dict(cross_gain, within_loss, above_control)`.
- [ ] Tests: identical weights give zero gain; `above_control` needs both directions.

#### Task 11: Command line
**Files:** `code/run.py`, `checks/test_run.py`, `README.md`.
**Produces:** `py -3.11 2000_label/code/run.py trial|lock|form|freeze|test|judge`. Result files open with mode `"x"`.
- [ ] Tests: `form` refuses without a lock; an edited locked file stops the step; `test` refuses before `freeze`.

### Stage B: trial and lock

#### Task 12: Trial with made-up labels
- [ ] `run.py trial`. Expected: recall within 0.03 of the false alarm rate everywhere. It prints seconds per run, the total estimate and the networks where arm T is not testable.
- [ ] **Stop and report the estimate to the user.** (For scale: the 12 runs of `time_order_g1` took 51 minutes.)
- [ ] All tests pass, `run.py lock`, publish "Lock the 2,000-label study".

### Stage C: form and test, once each

#### Task 13: Form on CIC and UNSW
- [ ] `run.py form`: 24 runs. Recount G1 and G7 from saved alarms with separate code; numbers must match.
- [ ] `run.py freeze`, publish "Results on CIC and UNSW". **Show the user the table before testing.**

#### Task 14: Test on the other networks
- [ ] `run.py test`: 24 runs. Every gap is tested, also those that failed in forming. Nothing is retuned.

#### Task 15: Judge and report
- [ ] `run.py judge` writes `results/verdict.json` and `results/REPORT.md`: each gap's verdict on CIC and UNSW, its number of confirmed networks, every failed run, and the limits below.
- [ ] `files.py compare`: no file outside `2000_label/` changed.
- [ ] Publish. Changes to `RESEARCH_GAPS.md`, the dashboard or the paper are a separate decision.

## 7. Limits

- All six networks were used before. Only InSDN is unused, and it stays sealed.
- One hour of delay, the 10% lane and 16 batches are assumptions.
- CIC attacks come mostly from one sender, so host counts help more there than in real use.
- G1 uses 25 inputs and the other gaps 13, so its detector differs from theirs.
- 2,000 random labels may hold very few attacks; such runs fail rather than get more labels.

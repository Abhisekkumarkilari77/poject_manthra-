# Gaps G1 to G11 with 2,000 labels: Step-by-Step Implementation Plan

Status: **version 3. Phase 1 is built; no real label has been read.** Changes made while building it are in `results/PHASE1_LOG.md`.

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:subagent-driven-development or superpowers:executing-plans, step by step.

**Goal:** train a detector that gets more out of 2,000 labelled flows by also learning from unlabelled flows of CIC-IDS2017 and UNSW-NB15, measure all eleven gaps on it, then test it on the other networks.

**Architecture:** one folder, `2000_label/`, that reads the existing project and writes only inside itself. A small network is pretrained on unlabelled flows, fine-tuned with at most 2,000 labels, and compared with a random forest given the same labels.

**Tech stack:** Python 3.11 (`py -3.11`), numpy, pandas, scikit-learn, LightGBM, PyTorch (CPU), pytest. Nothing to install.

## Contents

| Section | What |
|---|---|
| 0 | Gaps, rules, files, settings, run records |
| Phase 1 | Data, splits, pass marks (no real label) |
| Phase 2 | Label-efficient training (G1) |
| Phase 3 | Training for robustness and transfer (G4, G8, G9, G11) |
| Phase 4 | Trust and operation, report on CIC and UNSW (G2, G3, G5, G6, G7, G10) |
| Phase 5 | Test on four other networks and judge |

Each phase ends with a stop where you see the result before the next one starts.

## 0. Before any phase

### 0.1 The gaps and what this plan changes

"Now" is the result **without** a 2,000-label limit. Under the limit every gap starts unmeasured.

| Gap | Subject | Now | Change meant to fill it | Phase |
|---|---|---|---|---|
| G1 | works on a new network | not filled | pretraining, self-training, threshold from later labels | 2 |
| G2 | combined risk score | not filled | fusion fitted on the 2,000 labels | 4 |
| G3 | refuses when unsure | filled | same rule, new model | 4 |
| G4 | sensor errors | filled | sensor noise in training | 3 |
| G5 | explanations flag errors | not filled | none: measured on the new model | 4 |
| G6 | cheaper explanations | partly | same rule, new model | 4 |
| G7 | no leakage | filled | guards in code | 1, 4 |
| G8 | features that transfer | partly | feature choice from source and labels | 3 |
| G9 | resists an attacker | filled | attack copies in training | 3 |
| G10 | retrain only when needed | partly | retraining of the last layer only | 4 |
| G11 | joint loss | not filled | joint loss in fine-tuning | 3 |

A plan cannot promise that a gap fills. G5 and G6 failed their last new-network test, and G1 passed 1 of 12 time-ordered runs. No pass mark is lowered.

### 0.2 Rules for every phase

- All writes go below `2000_label/`, through `paths.out()`. Other project files are only read.
- Commits go **only to branch `2000-label`**: `bash 2000_label/publish.sh "message"`. `data/` stays local.
- Work from a checkout of `main` (the branch lacks the imported code).
- CIC and UNSW sealed labels are never read. InSDN stays sealed.
- No threshold, model choice or feature choice uses a report flow's label.
- Pretraining, scaling and self-training never see a flow that is scored.
- Addresses, ports and times are never model inputs.
- A phase is built on made-up labels, locked, and only then reads real labels. Locked files are never edited; a later phase adds new files. No second version after results.
- `PYTHONIOENCODING=utf-8`, at most 3 worker processes, one thread per worker.
- Test command: `py -3.11 -m pytest 2000_label/checks -q -p no:cacheprovider`.

Every step that writes code has the same loop: write the named tests, run them and see them **fail**, write the code, run them and see them **pass**, publish.

### 0.3 Review focus (inputs most likely to break things)

1. Fewer than 104 normal labels, or labels of one class only: no alarm from that detector, recorded. Never a default 0.5 cut.
2. A recording too short for any label to arrive: arm T is "not testable".
3. A run with no wrong decision (AURC, AUROC undefined): recorded, counted as not passed.
4. A class absent from the scored flows: the run does not pass.
5. A write outside the folder, or a changed locked file: stop.

### 0.4 Files

Names differ from those of earlier studies so that imports cannot collide. Code of other studies is loaded by file path with `paths.load`.

| File | Phase | Job |
|---|---|---|
| `settings.json` | 1 | every number |
| `code/paths.py` | 1 | folder guard, settings, `load(name, path)` |
| `code/snapshot.py` | 1 | hashes of all files outside the folder |
| `code/tables.py` | 1 | load the six networks, source rows |
| `code/split.py` | 1 | warm-up, lane, selection, report; labels in time |
| `code/measure.py` | 1 | counts, near copies, host rule |
| `code/marks.py` | 1 | one pass mark per gap |
| `code/run.py` | 1 | command line and locks; loads `phaseN.py` |
| `code/model.py` | 2 | scaler, encoder, pretraining |
| `code/train.py` | 2 | fine-tuning, forest, self-training, threshold |
| `code/recipe.py`, `code/phase2.py` | 2 | recipes, choice, label curve |
| `code/robust.py`, `code/phase3.py` | 3 | G4, G8, G9, G11, final model |
| `code/trust.py`, `code/operate.py`, `code/audit.py`, `code/phase4.py` | 4 | G2, G3, G5; G6, G10; G7; report run |
| `code/phase5.py` | 5 | test networks, judge |
| `checks/test_*.py`, `checks/recount.py` | all | tests; separate recount |

### 0.5 Settings (`settings.json`, written in step 1.1.3, then locked)

```json
{"seeds": [11, 22, 42, 101, 202, 303], "choose_seeds": [11, 22, 42], "labels": 2000, "curve": [500, 1000, 2000],
 "source_per_class": 1000, "source_check_normals": 1000, "label_weight": 5, "workers": 3,
 "delay_s": 3600, "first_batch": 200, "batches": 16, "warmup_share": 0.1, "warmup_max": 100000,
 "lane_share": 0.1, "selection_share": 0.3, "trust_flows": 40000,
 "encoder": {"hidden": 128, "corrupt": 0.3, "epochs": 10, "continue_epochs": 2, "batch": 1024, "lr": 0.002},
 "fine_tune": {"epochs": 30, "batch": 256, "lr_encoder": 0.0002, "lr_head": 0.002},
 "forest": {"trees": 200, "min_leaf": 2},
 "self_train": {"rounds": 2, "high": 0.99, "low": 0.01, "per_class": 5000, "weight": 0.3},
 "threshold": {"slices": 4, "folds": 5, "error": 0.005, "fewest_normals": 104}, "tie": 0.005,
 "g1": {"recall": 0.80, "false_alarms": 0.05},
 "g2": {"share": [18, 24], "neighbours": 5, "bootstrap": 200},
 "g3": {"miss": 0.10, "false_alarm": 0.05, "coverage": 0.5, "confidence": 0.95, "share": [10, 12], "novelty_quantile": 0.95, "novel_share": 0.10},
 "g4": {"timing": 0.05, "loss": [0.01, 0.05], "changed": 0.02, "f1_drop": 0.01},
 "g5": {"flows": 500, "background": 100, "auroc": 0.80, "wrong": 0.80, "correct": 0.20, "percentile": 85},
 "g6": {"flows": 2000, "repeats": 3, "trigger_quantile": 0.8, "time_saved": 0.5, "errors_explained": 0.8},
 "g8": {"agreement_min": 0.10, "trees": 100, "bootstrap": 1000},
 "g9": {"flows": 2000, "queries": 200, "strength": 5.0, "search": 12, "recall_after": 0.70, "f1_drop": 0.01},
 "g10": {"f1_gap": 0.01, "alarm_share": 0.5, "psi": 0.2, "adwin_delta": 0.002},
 "g11": {"joint_weight": 0.3, "cross_gain": 0.01, "within_loss": 0.01, "repeat": 2},
 "networks_needed": 3, "networks_needed_time": 2}
```

### 0.6 Runs and the record each one writes

| Setting name | Labels from | Source rows from | Scored |
|---|---|---|---|
| `cic`, `unsw` (within) | same network | none | selection or report |
| `cic2unsw`, `unsw2cic` (cross) | second network | first network | selection or report |
| `nidd`, `iot23`, `toniot`, `hikari` (test) | that network | CIC and UNSW | report |

Arms: **T** labels in time order (decides, not for HIKARI), **W** labels at random from the whole period, **Z** no target labels (cross and test only). Detectors: `final` and `forest`.

One JSON per run, `results/{stage}/{setting}_{detector}_{arm}_{seed}.json`, opened with mode `"x"`:

```json
{"setting": "cic2unsw", "detector": "final", "arm": "T", "seed": 11, "testable": true,
 "g1": {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "no_copies": [0, 0, 0, 0], "host_recall": 0.0, "z": [0, 0, 0, 0]},
 "g2": {"diff": 0.0, "low": 0.0, "high": 0.0}, "g3": {"accepted": true, "coverage": 0.0, "miss": 0.0, "false_alarm": 0.0},
 "g4": [{"loss": 0.01, "changed": 0.0, "f1_drop": 0.0}], "g5": {"shap": {"auroc": 0.0, "wrong": 0.0, "correct": 0.0}, "entropy": {}},
 "g6": {"time_saved": 0.0, "errors_explained": 0.0}, "g7": {"violations": 0},
 "g8": {"kept": [], "f1_chosen": 0.0, "f1_all": 0.0, "low": 0.0, "high": 0.0}, "g9": {"before": 0.0, "after": 0.0, "f1_drop": 0.0},
 "g10": {"f1_gap": 0.0, "alarm_share": 0.0, "never_gap": 0.0, "second_gap": 0.0},
 "g11": {"plain": 0.0, "joint": 0.0, "control": 0.0}}
```

Scores of every scored flow go to `data/alarms/` (local). Labelled flows go to `labels/{setting}_{detector}_{arm}_{seed}.csv` with columns `row, asked_at, arrived_at, label, family`.

**Which detector scores a flow (all gaps):** in arm T, the detector that was current when the flow's batch began. Samples are taken from batches in proportion to their size.

---

## Phase 1: data, splits and pass marks

**Goal:** all six networks load in one shape, every split and pass mark is tested, no real label is opened.

### Step 1.1: folder, guard, snapshot

**Files:** `code/paths.py`, `code/snapshot.py`, `settings.json`, `checks/conftest.py`, `checks/test_paths.py`.

```python
ROOT: Path; HERE: Path; SETTINGS: dict
def out(*parts: str) -> Path                 # parent folders made; ValueError if the result leaves HERE
def load(name: str, relative: str) -> module # importlib from a file path under ROOT
```

- [ ] 1.1.1 Write `test_out_inside` (`out("data","a.npz")` is under `HERE`) and `test_out_outside` (`out("..","x")` raises `ValueError`).
- [ ] 1.1.2 Write `paths.py`. It sets `sys.dont_write_bytecode = True` before any project import, so nothing is written into `src/`.
- [ ] 1.1.3 Write `settings.json` exactly as in 0.5.
- [ ] 1.1.4 Copy `context_g1_g8/code/files.py` to `code/snapshot.py` (it already skips its own study folder name). Run:
  `py -3.11 2000_label/code/snapshot.py snapshot 2000_label/data/project_before.json` (kept local: it lists every file on this computer)
  Expected: a file count and `0 unreadable`.
- [ ] 1.1.5 Publish "Phase 1: folder and settings".

### Step 1.2: load the six networks

**Files:** `code/tables.py`, `checks/test_tables.py`.

```python
@dataclass
class Net:
    name: str; p: np.ndarray            # (n, 6) duration, fwd/bwd packets, fwd/bwd bytes, is_udp
    counts: np.ndarray | None           # (n, 12) traffic-history counts
    y: np.ndarray; family: np.ndarray; group: np.ndarray
    sender: np.ndarray | None; minute: np.ndarray | None; row: np.ndarray
def load(name: str, fake: bool = False) -> Net
def inputs(net: Net, rows=None) -> np.ndarray            # float32: features(p) + counts = 25 columns; 13 without counts
def source_rows(net: Net, seed: int) -> Source           # x, p, counts, y, check_x (1,000 more normal flows)
```

Where each part comes from:

| Network | `p`, counts, sender, minute, group, row | Labels (joined by `row`) |
|---|---|---|
| cic, unsw | `context_g1_g8/data/{name}.npz` | `final.dev_labels(name)[row]`; family from `results/xids/data/{name}_family.parquet` |
| nidd, toniot | same | `results/g1g8_v2/c2/data/{name}.npz` at `row`, after checking its `p` there equals ours (that file has more rows) |
| iot23 | same | `context_g1_g8/data/iot23_y.npz`, same order |
| hikari | `results/g1g8_v2/c2/data/hikari.npz` (`p, group`); no counts, sender or minute; row = position | `y, family` of the same file |

- [ ] 1.2.1 Write tests: `test_fake_opens_no_label_file` (patch `np.load` to raise on label paths), `test_sealed_rows_absent` (`not final.is_holdout("cic")[net.row].any()`), `test_width` (25; HIKARI 13), `test_time_order` (`minute` never decreases), `test_source_balance` (1,000 normal, 1,000 attack, 1,000 check normals, no row twice).
- [ ] 1.2.2 Write `load`. Timed networks are sorted by `(minute, row)`. Family of a normal flow is `"-"`. `fake=True` gives labels from `np.random.default_rng(len(group)).random(n) < 0.3` and reads no label file.
- [ ] 1.2.3 Write `source_rows`: uniform random rows per class, seed `[seed, 11]`.
- [ ] 1.2.4 Run the tests, then print flows per network. Expected: 1,690,543; 1,322,922; 220,578; 166,329; 304,686; 429,964.
- [ ] 1.2.5 Publish.

### Step 1.3: splits and labels in time

**Files:** `code/split.py`, `checks/test_split.py`.

```python
def parts(net: Net, seed: int) -> dict[str, np.ndarray]        # warmup, lane, selection, report (row positions)
def labels_whole(net, parts, seed, budget=2000) -> np.ndarray
def labels_time(net, parts, seed, budget=2000) -> list[Step] | None
@dataclass
class Step: batch: int; start: float; labelled: np.ndarray; asked: np.ndarray; arrived: np.ndarray; selection: np.ndarray; report: np.ndarray
def save_labels(path: Path, net: Net, step: Step) -> None
```

Algorithm:

```text
timed network:
  warmup = first min(100000, n // 10) flows
  u = hash_array(group ^ (seed * 7919 + 5)) % 10              # one number per flow group
  lane      = every flow with u == 0            (warm-up flows included: they may be labelled)
  selection = after warm-up, u in 1,2,3         (cic and unsw only)
  report    = after warm-up, all other non-lane flows
hikari: warmup = u == 0, lane = u == 1, report = u >= 2

labels_time:
  # `minute` is the minute in which a flow ENDED. A flow is scored when it ends, so the stream is in that order.
  start = minute * 60 ; ready = (minute + 1) * 60 (+ 60 on cic, whose start times are cut to the minute)
  if start[-1] - start[len(warmup)] < delay_s: return None
  batches = engine.blocks(start, len(warmup), ceil((n - len(warmup)) / 16))
  broker  = engine.Broker(y, lane_mask, ready, budget, delay_s)
  ask first_batch random lane flows with ready <= start[first] - delay_s, at that time
  for each batch (lo, hi):
      labelled = broker.released(start[lo])
      then, unless this is the last batch, ask at start[lo] for (budget - asked) / (batches after this one), rounded up,
      more random, not yet asked lane flows with ready <= start[lo]
```

The budget is spread over the batches a network really has, so the last batch sees all of it. For a smaller `budget`, `first_batch` is scaled by `budget / 2000`.

- [ ] 1.3.1 Write tests: `test_groups_disjoint` (lane, selection, report share no group), `test_warmup_not_scored`, `test_budget` (`len(labelled) <= 2000` in every step), `test_arrival` (every arrived time <= the batch start), `test_short_recording` (ten minutes of flows gives `None`), `test_repeatable`, `test_label_file_columns`.
- [ ] 1.3.2 Write `parts`, then `labels_whole` (`choose.random_choice` of `label_choice_g1/code/choose.py` over the lane), then `labels_time`.
- [ ] 1.3.3 Run on all six networks with `fake=True`; print flows per part, labels per step and which networks return `None`.
- [ ] 1.3.4 Publish.

### Step 1.4: counts and pass marks (fixed before any real label)

**Files:** `code/measure.py`, `code/marks.py`, `checks/test_marks.py`, `checks/test_measure.py`.

```python
def counts(y, alarm) -> list[int]                      # engine.confusion: tp, fp, tn, fn
def near_copy(p_scored, p_labelled) -> np.ndarray      # same packets, bytes, protocol and round(log1p(duration), 2)
def host_recall(net, labelled, scored) -> float | None # reach.best_recall(y, reach.name_tag(...))[0]; None on hikari (no hosts)
def g1(runs) ... g11(runs) -> dict(passed: bool, weak: bool, count: int, needed: int)
def verdict(passed_T: bool | None, passed_W: bool) -> str
```

The marks (`runs` are the records of 0.6, one arm at a time):

| Mark | Runs used | Passes when | Weak when |
|---|---|---|---|
| g1 | cross, detector final | every run: recall >= 0.80, false alarms <= 0.05, macro-F1 above `z` | fails on `no_copies`, or `host_recall` >= 0.80 in every run |
| g2 | within and cross, per detector | `high < 0` in at least 18 of 24 | |
| g3 | within | no accepted run has miss > 0.10 or false alarm > 0.05, and >= 10 of 12 accepted with coverage >= 0.5 | |
| g4 | within, final and forest | every run and loss: changed <= 0.02, f1_drop <= 0.01 | |
| g5 | within, both detectors | mean over seeds: auroc >= 0.80, wrong >= 0.80, correct <= 0.20; judged for `shap` and for `entropy` | only `entropy` passes (narrower claim) |
| g6 | within, per detector | every run: time_saved >= 0.5, errors_explained >= 0.8 | |
| g7 | all | violations = 0 | |
| g8 | cross | every run: f1_chosen > f1_all and low > 0; nothing kept fails | |
| g9 | within | every run: after >= 0.70 and f1_drop <= 0.01 | |
| g10 | within, both detectors | every run: f1_gap <= 0.01 and alarm_share <= 0.5 | `never_gap` or `second_gap` also <= 0.01 everywhere |
| g11 | mean over seeds | cross: joint - plain >= 0.01 and joint > control in both directions; within: plain - joint <= 0.01 | |

Verdicts: `Filled` (arm T passes), `Filled, whole period only` (T fails or is not testable, W passes), `Not filled`.

- [ ] 1.4.1 Write one at-the-limit test per mark, for example `test_g1_edge`: recall 0.80 with false alarms 0.05 passes; 0.7999 or 0.0501 fails. Also `test_missing_run_raises`, `test_nan_fails`, `test_absent_class_fails`, `test_verdicts`.
- [ ] 1.4.2 Write `measure.py` and `marks.py`. Each mark asserts it received exactly the runs in its row.
- [ ] 1.4.3 Publish.

### Step 1.5: command line, locks, first estimate

**Files:** `code/run.py`, `checks/test_run.py`, `README.md`.

```text
py -3.11 2000_label/code/run.py  trial N | lock N | choose | robust | report | test | judge
```

`run.py` never changes after lock 1: it loads `phase2.py` to `phase5.py` when asked. `lock N` writes `results/lock_N.json` with the SHA-256 of `settings.json`, `PLAN.md`, every file in `code/` and `checks/`, every input table of step 1.2 and every project file the study imports, and refuses if a file of an earlier lock changed.

- [ ] 1.5.1 Write tests: `test_command_refused_without_lock`, `test_changed_file_stops`, `test_no_overwrite`.
- [ ] 1.5.2 Write `run.py`.
- [ ] 1.5.3 `run.py trial 1`: time one 200-tree forest fit and one 30-epoch training of a 25-128-128-1 network on 4,000 made-up rows, and multiply by the number of fits of phases 2 to 5. It is rough; phase 2 gives a better one.
- [ ] 1.5.4 All tests pass. `run.py lock 1`. Publish "Phase 1 locked".

**Stop 1.** Report: tests, flows per part, networks not testable in time, the estimate.

---

## Phase 2: label-efficient training (G1)

**Goal:** one recipe, chosen by a rule fixed in advance, that does the most with 2,000 labels.

### Step 2.1: pretraining without labels

**Files:** `code/model.py`, `checks/test_pretrain.py`.

```python
class Scaler:   fit(x), __call__(x) -> float32            # QuantileTransformer(200, normal), clipped to -3..3
class Encoder(torch.nn.Module):  inputs -> 128 SiLU -> 128 SiLU
def pretrain(x, seed, start=None, epochs=10) -> tuple[Encoder, Scaler]
def warmup_inputs(net, parts, rows) -> np.ndarray         # raises ValueError for a row outside the warm-up
def base_encoder(seed, width) -> tuple[Encoder, Scaler]   # CIC and UNSW warm-up; cached in data/encoder_{seed}_{width}.pt
```

```text
for each epoch, for each batch of 1024 flows xb:
    mask = random(xb.shape) < 0.30
    other = values of the same column taken from random flows of x
    loss = mean((decoder(encoder(where(mask, other, xb))) - xb) ** 2)
    AdamW step, lr 0.002            # the decoder is thrown away afterwards
```

- [ ] 2.1.1 Write tests: `test_rebuild_beats_column_mean`, `test_same_seed_same_weights`, `test_scored_row_refused`.
- [ ] 2.1.2 Write `model.py` with `torch.set_num_threads(1)` and a seeded generator.
- [ ] 2.1.3 Build the 6 encoders of width 25 and 6 of width 13 (HIKARI). This reads no label. Record rebuild error per seed.
- [ ] 2.1.4 Publish.

### Step 2.2: fine-tuning, forest, self-training, threshold

**Files:** `code/train.py`, `checks/test_train.py`.

```python
def fine_tune(encoder, scaler, x, y, weight, seed, env=None, augment=None, extra_loss=None, freeze_encoder=False) -> Model
def fit_forest(x, y, weight, seed) -> Model                 # 200 trees, min leaf 2, balanced classes
class Model:  probability(x) -> np.ndarray ; margin(x) -> np.ndarray
def weights(n_source, n_labels) -> tuple                    # labels together weigh 5 x the source rows
def self_train(fit, x, y, w, x_unlabelled) -> Model
def set_threshold(fit, x, y, w, source, time_of_label) -> float | None
@dataclass class Fitted:  model: Model; threshold: float | None   # None: this detector raises no alarm
```

- Fine-tuning: new output layer; 30 epochs; lr 0.0002 encoder, 0.002 output layer; batch 256; loss weighted by class and `weight`. `augment(epoch, margin) -> x` may replace the training inputs of an epoch; `extra_loss(loss_per_row, env)` may add a term. Phase 3 uses both.
- Self-training, 2 rounds: score the unlabelled flows (lane flows that have finished); take at most 5,000 with probability > 0.99 as attack and 5,000 with < 0.01 as normal, highest confidence first; refit from scratch with them, all pseudo-labels together weighing 0.3 of the real labels.
- Threshold:

```text
arm T: sort labels by flow time, cut into 4 equal slices
       for i = 2, 3, 4: train on source + slices before i; score slice i
                        (skip a slice whose training part has one class only)
arm W: 5 stratified folds instead of slices
arm Z: train on source only; score the 1,000 source check normals
cut = engine.cautious_cut(scores of normal flows, 0.005); None if fewer than 104 normals
final model = trained on source + all labels
```

- [ ] 2.2.1 Write tests: `test_too_few_normals` (103 gives `None`), `test_one_class` (no alarm, no crash), `test_separable` (recall >= 0.99, false alarms <= 0.05), `test_made_up_labels` (recall within 0.03 of the false alarm rate), `test_no_later_labels` (changing a later label leaves earlier slice scores unchanged), `test_pseudo_weight`, `test_repeatable`.
- [ ] 2.2.2 Write `fit_forest`, `fine_tune`, `weights`.
- [ ] 2.2.3 Write `self_train`, then `set_threshold`.
- [ ] 2.2.4 Publish.

### Step 2.3: the five recipes

**Files:** `code/recipe.py`, `checks/test_recipe.py`.

| Recipe | Model | Detail |
|---|---|---|
| R1 | forest | the comparator |
| R2 | network, no pretraining | random start; both parts learn at 0.002, so it is not handicapped |
| R3 | pretrained network | base encoder |
| R4 | R3 + self-training | |
| R5 | mean of R1 and R4 probabilities | its own threshold by the same rule |

```python
@dataclass class RunData: x; y; time; source; check_x; unlabelled; encoder; scaler; seed; arm
def fit_recipe(name: str, data: RunData) -> Fitted
def run_steps(recipe, setting, arm, seed, part: "selection" | "report") -> Scores   # one Fitted per step, scores of that step's flows
def choose(records: list[dict], tie: float) -> str
```

- [ ] 2.3.1 Write tests: `test_r5_is_mean`, `test_tie_goes_to_first`, `test_missing_run_raises`, `test_selection_only` (a run with `part="selection"` reads no report label; checked by blanking them).
- [ ] 2.3.2 Write `fit_recipe` and `run_steps`.
- [ ] 2.3.3 Write `choose`: score = the **lowest** over the four settings of the mean macro-F1 over seeds 11, 22, 42, arm T. Highest wins; within 0.005 the earlier recipe wins.
- [ ] 2.3.4 Publish.

### Step 2.4: rehearse, lock, choose

**File:** `code/phase2.py`.

- [ ] 2.4.1 `run.py trial 2`: the whole of phase 2 with made-up labels, one seed. Expected: recall within 0.03 of the false alarm rate in every run. Prints the time of phases 2 to 5.
- [ ] 2.4.2 All tests pass. `run.py lock 2`. Publish.
- [ ] 2.4.3 `run.py choose`: 5 recipes x 4 settings x 3 seeds on the selection part. Writes `results/recipe.json` (every score and the winner).
- [ ] 2.4.4 Same command then runs the label curve: R1 and the winner with 500, 1,000 and 2,000 labels. Writes `results/label_curve.csv` (`recipe, labels, setting, seed, recall, false_alarms, macro_f1, train_seconds`). This is the evidence for "more efficient".
- [ ] 2.4.5 Publish.

**Stop 2.** Report the recipe table and label curve. If R1 wins, the forest is the model and this is said plainly; G9 and G11 are still measured on the network.

---

## Phase 3: training for robustness and transfer (G4, G8, G9, G11)

**Goal:** the final model, fixed before any report flow is scored, and tested code for the four gaps.

Phase 3 adds `code/robust.py` and uses the `augment` and `extra_loss` hooks of `fine_tune`. The 12 counts of a flow are never changed by an attack or a sensor error.

```python
def sensor_augment(p, counts, y, seed) -> augment
def attack_augment(p, counts, y, seed) -> augment
def joint_loss(weight) -> extra_loss
def measure_g4(fitted, net, rows) -> list[dict]
def measure_g8(data: RunData, rows) -> dict
def measure_g9(fitted, fitted_plain, net, rows, seed) -> dict
def fit_g11(data: RunData) -> dict[str, Fitted]          # plain, joint, control
```

### Step 3.1: G4, sensor errors

- [ ] 3.1.1 Write tests: `test_zero_error_changes_nothing`, `test_counts_untouched`, `test_every_second_epoch`.
- [ ] 3.1.2 Write `sensor_augment`: on even epochs return the inputs unchanged; on odd epochs `features(sensor_error(p, 0.05, 0.05, rng))` joined with the same counts.
- [ ] 3.1.3 Write `measure_g4`: for loss 0.01 and 0.05, with duration error 0.05, rescore the same rows with the same detector and threshold. Record `changed` (share of alarms that differ) and `f1_drop` (clean macro-F1 minus noisy).

### Step 3.2: G9, attacker

```text
training (attack rows only), epoch e of 30:
    strength = 1.5 + 3.5 * min(1, (e + 1) / 15)
    best = original row
    12 times: candidate = features.perturb(best or original, strength)
              reject unless features.valid_change(original, candidate, strength)
              keep it if the current network's margin is lower
    train on the best copy in place of the original

measurement:
    pick 2,000 attack flows of the scored part, detected or not (all, if fewer)
    score(f13) = detector.probability(f13 joined with those flows' counts)
    result = final.attack(p, score, threshold, 5.0, [10, 50, 200], seed)
    before = share detected ; after = lower of the two search kinds at 200 queries of (detected and not evaded)
    f1_drop = clean macro-F1 of the plain detector minus that of the robust one
```

- [ ] 3.2.1 Write tests: `test_changes_are_valid`, `test_only_attacks_changed`, `test_after_not_above_before`, `test_counts_follow_rows`.
- [ ] 3.2.2 Write `attack_augment`.
- [ ] 3.2.3 Write `measure_g9`.

### Step 3.3: G11, joint loss

| Model | Loss | Training rows |
|---|---|---|
| plain | class loss | source + labels, 30 epochs |
| joint | class + 0.3 x variance of the mean loss across environments | rows repeated twice, 30 epochs |
| control | class loss | same rows and epochs as joint |

Environments: cross runs 0 = source, 1 = target labels; within runs the four time slices of the labels.

- [ ] 3.3.1 Write tests: `test_zero_weight_equals_control`, `test_one_environment_adds_nothing`.
- [ ] 3.3.2 Write `joint_loss` and `fit_g11`. All three start from the same encoder and seed.

### Step 3.4: G8, feature choice

- [ ] 3.4.1 Write tests: `test_agreeing_column_kept`, `test_reversed_column_dropped`, `test_nothing_kept_fails`, `test_bootstrap_of_equal_alarms_is_zero`.
- [ ] 3.4.2 Write the choice: for each input column, AUC of attack against normal in the source rows and in the labelled rows; keep it when both are at least 0.10 from 0.5 on the same side.
- [ ] 3.4.3 Write `measure_g8`: forests of 100 trees on the kept columns and on all columns, each with its own threshold by step 2.2. Macro-F1 of both, and a 95% interval of the difference from 1,000 paired draws (draw the eight cells of label x alarm A x alarm B from a multinomial).

### Step 3.5: decide the final model

- [ ] 3.5.1 Define the robust variant of the chosen recipe: network recipes train with both augmentations together (sensor noise on odd epochs, attack copies on all); a forest gets one noisy copy of every row and one random valid change of every attack row; R5 does both.
- [ ] 3.5.2 Write `code/phase3.py`: fit the chosen recipe and its robust variant in the four settings, arm T, seeds 11, 22, 42, selection part.
- [ ] 3.5.3 `run.py trial 3` on made-up labels. Tests pass. `run.py lock 3`. Publish.
- [ ] 3.5.4 `run.py robust`. Rule: the robust variant is the final model **if** its macro-F1 is no more than 0.01 below the recipe in all four settings; otherwise the recipe is, and the variant is reported beside it. Write `results/final_model.json`.
- [ ] 3.5.5 Publish.

**Stop 3.** Report the final model and the numbers behind the choice.

---

## Phase 4: trust and operation, then the CIC and UNSW report (G2, G3, G5, G6, G7, G10)

**Goal:** a verdict on all eleven gaps on CIC and UNSW, from flows never used for any choice.

Everything here is measured for two detectors, `final` and `forest`, on a seeded sample of 40,000 report flows (G10 uses all report flows).

### Step 4.1: out-of-fold signals (used by G2, G3, G5)

**File:** `code/trust.py`.

```python
def folds(data: RunData) -> list[Fold]      # 5 folds of the labels: detector, committee, RiskModel, train and held-out rows
def labelled_signals(folds) -> DataFrame    # per labelled flow, from the fold that did not see it
```

- [ ] 4.1.1 Write test `test_no_flow_scored_by_its_own_fold`.
- [ ] 4.1.2 For each fold fit the detector (same recipe and threshold), a committee (logistic regression, decision tree, LightGBM, through `models.baseline`), and `RiskModel(detector, committee, x_train, 5, seed).anchor(x_train)`.
- [ ] 4.1.3 For each labelled flow record `probability, wrong, signals` (uncertainty, novelty, disagreement) from its held-out fold.

### Step 4.2: G2, combined risk score

- [ ] 4.2.1 Write tests: `test_perfect_risk_beats_random`, `test_no_wrong_gives_nan`.
- [ ] 4.2.2 `weights = risk.fit_fusion(labelled signals, wrong)`; equal weights if all right or all wrong. Best single signal = lowest `risk.aurc` on the labels.
- [ ] 4.2.3 On the scored sample: `diff = aurc(fused) - aurc(best single)`, with a 95% interval from 200 draws of flows. Pass needs `high < 0`.

### Step 4.3: G3, refusing

- [ ] 4.3.1 Write tests: `test_no_threshold_refuses`, `test_novel_traffic_refuses`, `test_scored_labels_do_not_move_threshold`.
- [ ] 4.3.2 `tau = risk.fit_policy(fused labelled risk, y, predicted, limits)` with miss 0.10, false alarm 0.05, coverage 0.5, confidence 0.95.
- [ ] 4.3.3 Refuse the run if `tau` is `None` or more than 10% of scored flows have a novelty signal above 0.95. Else record coverage, miss and false alarm rate of the flows with risk <= `tau`.

### Step 4.4: G5, explanations that flag errors

- [ ] 4.4.1 Write tests: `test_direction_from_labels_only`, `test_threshold_false_flag_rate`.
- [ ] 4.4.2 With `final.error_signals(detector, committee, background, novelty, x, seed)` (100 labelled flows as background) get `strength` and `entropy` for the labelled flows (fold models) and for 500 scored flows.
- [ ] 4.4.3 For each of the two signals: direction = side of AUROC 0.5 on the labelled flows; flag threshold = 85th percentile among correctly classified labelled flows; on the scored flows record AUROC, share of wrong decisions flagged, share of right ones flagged.

### Step 4.5: G6, cheaper explanations

**File:** `code/operate.py`.

- [ ] 4.5.1 Write tests: `test_explaining_all_saves_nothing`, `test_errors_counted_among_triggered`.
- [ ] 4.5.2 Trigger = alarm, or `RiskModel.fast_risk` above its 0.8 quantile on the labelled flows.
- [ ] 4.5.3 On 2,000 scored flows, time (a) explaining all, (b) risk scoring plus explaining the triggered, 3 repeats each, medians. `time_saved = 1 - b / a`; `errors_explained` = share of wrong decisions that were triggered.

### Step 4.6: G10, retrain only after an alarm

- [ ] 4.6.1 Write tests: `test_identical_batches_no_alarm`, `test_shift_raises_alarm`, `test_labels_never_exceed_budget`, `test_never_keeps_first`.
- [ ] 4.6.2 Replay arm T four ways: `every` (refit each batch), `alarm`, `never`, `second`. The same labels arrive in all four; only the refit times differ. A network refit trains the output layer only (`freeze_encoder=True`).
- [ ] 4.6.3 Alarm for a batch: `drift.input_change(warm-up sample, batch)["psi"] > 0.2`, or `Adwin(0.002).update(errors on newly arrived labels)` is true.
- [ ] 4.6.4 Record `f1_gap` (every minus alarm), `alarm_share`, `never_gap`, `second_gap`.

### Step 4.7: G7, audit

**Files:** `code/audit.py`, `checks/recount.py`.

- [ ] 4.7.1 Write tests with one planted fault each: shared group, early label, scored row in pretraining, scored row pseudo-labelled, edited locked file, changed count.
- [ ] 4.7.2 `audit(run) -> dict(violations, details)` checks all six from the saved files.
- [ ] 4.7.3 `recount.py` recomputes the G1 counts from `data/alarms/` without importing `measure.py`.

### Step 4.8: rehearse, lock, report

**File:** `code/phase4.py`.

- [ ] 4.8.1 For each of the 24 runs (4 settings x 6 seeds), each arm (T, W, and Z for cross) and each detector: run the steps, score the **report** flows, measure every gap, write the record. Runs already written are skipped, so a stopped run can be restarted.
- [ ] 4.8.2 `run.py trial 4` on made-up labels, one seed. Expected: every record has every field; G7 violations 0.
- [ ] 4.8.3 All tests pass. `run.py lock 4`. Publish.
- [ ] 4.8.4 `run.py report`, once.
- [ ] 4.8.5 `py -3.11 2000_label/checks/recount.py`. Expected: counts equal in every run.
- [ ] 4.8.6 Write `results/verdict_cic_unsw.json` and `results/REPORT_CIC_UNSW.md`: one row per gap with arm T, arm W, verdict, every failed run. Publish.

**Stop 4.** Show the table for all eleven gaps before any test network is scored.

---

## Phase 5: test on the other networks and judge

**Goal:** how far each gap holds outside CIC and UNSW. Nothing is retuned.

### Step 5.1: prepare

**File:** `code/phase5.py`.

- [ ] 5.1.1 For each test network and seed, continue the base encoder for 2 epochs on that network's warm-up (HIKARI: width 13, its warm-up groups). No label is read.
- [ ] 5.1.2 Source rows: 1,000 per class from CIC and 1,000 per class from UNSW.
- [ ] 5.1.3 HIKARI runs arms W and Z only, with 13 inputs. G4 and G9 run on it too: its flow primitives are saved.

### Step 5.2: rehearse, lock, test

- [ ] 5.2.1 `run.py trial 5` with made-up labels, one seed.
- [ ] 5.2.2 All tests pass. `run.py lock 5`. Publish.
- [ ] 5.2.3 `run.py test`, once: 4 networks x 6 seeds, every gap, also those that failed on CIC and UNSW.
- [ ] 5.2.4 Recount as in 4.8.5. Publish.

### Step 5.3: judge

- [ ] 5.3.1 Apply each mark to a network's 6 runs with the same share: "all runs" stays all; G2 and G3 need 5 of 6; G5 and G11 use the mean. Marks that say "within" apply to these 6 runs. G11 has no within loss here.
- [ ] 5.3.2 A gap is **confirmed** when its mark holds on 3 of 4 networks (arm T: 2 of 3). A gap not filled on CIC and UNSW stays not filled whatever the test shows.
- [ ] 5.3.3 `run.py judge`: `results/verdict.json` and `results/REPORT.md` with each gap's verdict on CIC and UNSW, networks confirmed, every failed run, and the limits below.
- [ ] 5.3.4 `snapshot.py snapshot 2000_label/data/project_after.json`, then `snapshot.py compare 2000_label/data/project_before.json 2000_label/data/project_after.json`. Expected: `0 different`, apart from files you changed yourself since phase 1.
- [ ] 5.3.5 Publish.

**Stop 5.** Report the final table. Changing `RESEARCH_GAPS.md`, the dashboard or the paper is a separate decision.

---

## Limits

- CIC, UNSW and the four test networks were all used before. This is development and repeat evidence, not an independent test.
- The recipe was designed knowing earlier failures, the time-order false alarms among them.
- Choosing the recipe uses more CIC and UNSW labels than 2,000; each trained detector uses at most 2,000.
- The counts are held fixed in G4 and G9, which favours the model.
- The threshold comes from models trained on earlier slices, applied to a model trained on all labels.
- CIC attacks come mostly from one sender, so host counts help more there than in real use. Its warm-up is a day without attacks.
- One hour of delay, the 10% lane and 16 batches are assumptions.
- On 5G-NIDD about a third of the report flows are scored with 127 labels only: three minutes hold two thirds of the flows, which leaves 7 batches, and few flows had finished an hour before scoring began.
- Pretraining reads unlabelled traffic of the judged network's warm-up, so arm Z means "no target labels", not "no target traffic".

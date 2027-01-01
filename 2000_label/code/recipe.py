"""The five recipes, their replay over a setting, and the rule that chooses one.

A setting is (network scored and labelled, networks that give source rows). Source rows are drawn outside a source
network's report part, so that no report label ever reaches a choice.
"""
import time as clock
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np

import model as pretraining
import split
import tables
import train
from paths import SETTINGS
from train import Fitted, Rows

NAMES = ("R1", "R2", "R3", "R4", "R5")
CHOOSE_ON = ("cic", "unsw", "cic2unsw", "unsw2cic")
PLAN = {"cic": ("cic", ()), "unsw": ("unsw", ()), "cic2unsw": ("unsw", ("cic",)), "unsw2cic": ("cic", ("unsw",)),
        **{n: (n, ("cic", "unsw")) for n in ("nidd", "iot23", "toniot", "hikari")}}


FAKE = False  # trials set this: made-up labels, and no label file is opened


@lru_cache(maxsize=None)
def load_net(name):
    return tables.load(name, fake=FAKE)


def encoder_for(seed, width):
    return pretraining.base_encoder(seed, width)


@dataclass
class RunData:
    labels: Rows             # target flows whose labels have arrived
    time: np.ndarray         # when they ended; None outside arm T
    source: Rows             # None within a network
    check_x: np.ndarray      # further normal source flows, for the threshold without target labels
    unlabelled: Rows         # finished lane flows of the target without a label
    encoder: object
    scaler: object
    seed: int
    arm: str


@dataclass
class Scores:
    testable: bool
    rows: np.ndarray         # scored flows, as positions in the target network
    p: np.ndarray
    alarm: np.ndarray
    batch: np.ndarray
    thresholds: list = field(default_factory=list)
    fitted: list = field(default_factory=list)      # only with keep_models
    steps: list = field(default_factory=list)       # split.Step of arm T
    labelled: np.ndarray = None                     # labels the last model had
    pseudo_ids: set = field(default_factory=set)
    seconds: float = 0.0


def source_of(sources, width, seed):
    """(source rows, check normals) from the source networks, cut to the target's inputs; (None, None) without sources."""
    if not sources:
        return None, None
    rows, checks = [], []
    for name in sources:
        net = load_net(name)
        y = net.y.copy()
        y[split.parts(net, seed)["report"]] = -1
        s = tables.source_rows(replace(net, y=y), seed)
        counts = None if width == 13 else s.counts
        rows.append(Rows(s.x[:, :width], s.p, counts, s.y, np.ones(len(s.y)), np.full(len(s.y), -1)))
        checks.append(s.check_x[:, :width])
    return Rows.concat(*rows), np.concatenate(checks)


def _rows(net, ids):
    counts = None if net.counts is None else net.counts[ids]
    return Rows(tables.inputs(net, ids), net.p[ids], counts, np.full(len(ids), -1), np.ones(len(ids)), np.asarray(ids))


def batches(setting, arm, seed, part, budget=None, encoder=None):
    """Yields (step, RunData, ids to score) for each batch, once for W and Z. None when arm T cannot be tested."""
    target, sources = PLAN[setting]
    net = load_net(target)
    parts = split.parts(net, seed)
    steps = split.labels_time(net, parts, seed, budget) if arm == "T" else None
    if arm == "T" and steps is None:
        return None
    width = 13 if net.counts is None else 25
    source, check_x = source_of(sources, width, seed)
    encoder, scaler = encoder or encoder_for(seed, width)
    lane = _rows(net, parts["lane"])  # no labels: they are filled in for the flows that were asked
    ready = None if net.minute is None else (net.minute[lane.id] + 1) * 60 + (60 if net.name == "cic" else 0)

    def data(labelled, finished):
        at = np.searchsorted(lane.id, labelled)
        labels = replace(lane.take(at), y=net.y[labelled])
        rest = finished.copy()
        rest[at] = False
        return RunData(labels, net.minute[labelled] if arm == "T" else None, source, check_x, lane.take(rest),
                       encoder, scaler, seed, arm)

    def walk():
        if arm == "T":
            for step in steps:
                yield step, data(step.labelled, ready <= step.start), getattr(step, part)
        else:
            labelled = split.labels_whole(net, parts, seed, budget) if arm == "W" else np.empty(0, int)
            yield None, data(np.sort(labelled), np.ones(len(lane), bool)), parts[part]

    return walk()


def fit_recipes(names, data, trainers=None):
    """{name: (Fitted, training seconds)}. Recipes that need the same fits share them.

    trainers may replace "forest"(rows, seed) and "network"(rows, encoder, scaler, seed, lr_encoder).
    """
    use = dict(forest=lambda r, seed: train.fit_forest(r.x, r.y, r.w, seed),
               network=lambda r, enc, sc, seed, lr: train.fine_tune(enc, sc, r.x, r.y, r.w, seed, lr_encoder=lr))
    use.update(trainers or {})
    seed = data.seed

    def pretrained(rows):
        return use["network"](rows, data.encoder, data.scaler, seed, None)

    def random_start(rows):  # the same scaling, both parts at the head's learning rate
        encoder = pretraining.new_layer(lambda: pretraining.Encoder(rows.x.shape[1]), seed)
        return use["network"](rows, encoder, data.scaler, seed, SETTINGS["fine_tune"]["lr_head"])

    fit = dict(R1=lambda rows: use["forest"](rows, seed), R2=random_start, R3=pretrained,
               R4=lambda rows: train.self_train(pretrained, rows, data.unlabelled))
    nothing = not len(data.labels) and data.source is None
    done = {}
    for name in [n for n in fit if n in names or ("R5" in names and n in ("R1", "R4"))]:
        began = clock.perf_counter()
        if nothing:
            done[name] = (train.constant(0), np.empty(0), np.empty(0, int), 0.0)
            continue
        final = fit[name](train.training_rows(data.labels, data.source))
        scores, y = train.held_out(fit[name], data.labels, data.source, data.time, data.check_x, seed)
        done[name] = (final, scores, y, clock.perf_counter() - began)
    if "R5" in names:
        a, b = done["R1"], done["R4"]
        done["R5"] = (train.mean_model(a[0], b[0]), (a[1] + b[1]) / 2, a[2], a[3] + b[3])
    return {n: (Fitted(done[n][0], train.threshold_from(done[n][1], done[n][2])), done[n][3]) for n in names}


def run_steps(names, setting, arm, seed, part, budget=None, encoder=None, trainers=None, keep_models=False):
    """{name: Scores} over every batch of the setting."""
    walk = batches(setting, arm, seed, part, budget, encoder)
    if walk is None:
        empty = np.empty(0, int)
        return {n: Scores(False, empty, np.empty(0), empty.astype(bool), empty) for n in names}
    net = load_net(PLAN[setting][0])
    got = {n: Scores(True, [], [], [], []) for n in names}
    for k, (step, data, scored) in enumerate(walk):
        x = tables.inputs(net, scored)
        for name, (fitted, seconds) in fit_recipes(names, data, trainers).items():
            s = got[name]
            p = fitted.model.probability(x)
            s.rows.append(scored)
            s.p.append(p)
            s.alarm.append(fitted.alarm(p))
            s.batch.append(np.full(len(scored), k))
            s.thresholds.append(fitted.threshold)
            s.seconds += seconds
            s.pseudo_ids |= fitted.model.pseudo_ids
            s.labelled = data.labels.id
            if keep_models:
                s.fitted.append(fitted)
            if step is not None:
                s.steps.append(step)
    for s in got.values():
        s.rows, s.p, s.alarm, s.batch = (np.concatenate(v) for v in (s.rows, s.p, s.alarm, s.batch))
    return got


def recipe_scores(records):
    """{recipe: {setting: mean macro-F1 over the seeds}} from one record per recipe, setting and seed."""
    got = {(r["recipe"], r["setting"], r["seed"]): r["macro_f1"] for r in records}
    want = {(r, s, k) for r in NAMES for s in CHOOSE_ON for k in SETTINGS["choose_seeds"]}
    assert len(records) == len(got) and set(got) == want, "not every run of every recipe"
    return {r: {s: float(np.mean([got[r, s, k] for k in SETTINGS["choose_seeds"]])) for s in CHOOSE_ON} for r in NAMES}


def choose(records, tie):
    """The recipe whose worst setting is best; within `tie` of it the earlier recipe wins."""
    worst = {r: min(v.values()) for r, v in recipe_scores(records).items()}
    best = max(worst.values())
    return next(r for r in NAMES if round(best - worst[r], 9) <= tie)

"""Forest, fine-tuning, self-training and the threshold.

`fit` is any function from Rows to a Model; later phases pass their own to change how a model is trained.
"""
import copy
from dataclasses import dataclass, replace

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold, StratifiedKFold

import model as pretraining
from paths import SETTINGS, load as load_file

CUT = SETTINGS["threshold"]


@dataclass
class Rows:
    x: np.ndarray            # model inputs
    p: np.ndarray            # the six flow values, for sensor errors and attacks
    counts: np.ndarray       # or None
    y: np.ndarray            # -1 where unknown
    w: np.ndarray
    id: np.ndarray           # position in its network, -1 for source rows

    def __len__(self):
        return len(self.y)

    def take(self, i):
        return Rows(*(None if v is None else v[i] for v in vars(self).values()))

    @staticmethod
    def concat(*parts):
        return Rows(*(None if values[0] is None else np.concatenate(values) for values in zip(*(vars(r).values() for r in parts))))


class Model:
    """probability(x) and margin(x) of raw inputs. The network also keeps its encoder, head and scaler."""

    def __init__(self, probability, margin, **kept):
        self._probability, self._margin = probability, margin
        self.pseudo_ids = set()
        self.__dict__.update(kept)

    def probability(self, x):
        return np.asarray(self._probability(x), dtype=np.float64) if len(x) else np.empty(0)

    def margin(self, x):
        return np.asarray(self._margin(x), dtype=np.float64) if len(x) else np.empty(0)


@dataclass
class Fitted:
    model: Model
    threshold: float         # None: this detector raises no alarm

    def alarm(self, probability):
        p = np.asarray(probability, dtype=np.float64)
        return np.zeros(len(p), bool) if self.threshold is None else p >= self.threshold


def constant(value):
    return Model(lambda x: np.full(len(x), float(value)), lambda x: np.full(len(x), float(value) - 0.5))


def mean_model(a, b):
    def probability(x):
        return (a.probability(x) + b.probability(x)) / 2

    got = Model(probability, lambda x: probability(x) - 0.5, parts=(a, b))
    got.pseudo_ids = a.pseudo_ids | b.pseudo_ids
    return got


def weights(n_source, n_labels):
    """Per-row weight of a source row and of a label: the labels together weigh 5 times the source rows."""
    return (1.0, SETTINGS["label_weight"] * n_source / n_labels) if n_source and n_labels else (1.0, 1.0)


def training_rows(labels, source):
    if source is None:
        return replace(labels, w=np.ones(len(labels)))
    w_source, w_label = weights(len(source), len(labels))
    own = replace(source, w=np.full(len(source), w_source))
    return Rows.concat(own, replace(labels, w=np.full(len(labels), w_label))) if len(labels) else own


def fit_forest(x, y, weight, seed):
    if len(np.unique(y)) < 2:
        return constant(y[0] if len(y) else 0)
    forest = RandomForestClassifier(SETTINGS["forest"]["trees"], min_samples_leaf=SETTINGS["forest"]["min_leaf"],
                                    class_weight="balanced", n_jobs=1, random_state=seed).fit(x, y, sample_weight=weight)

    def probability(z):
        return forest.predict_proba(z)[:, 1]

    return Model(probability, lambda z: probability(z) - 0.5, forest=forest)


def _net_model(encoder, head, scaler):
    def margin(x):
        with torch.no_grad():
            z = torch.from_numpy(scaler(x))
            return torch.cat([head(encoder(part)).squeeze(1) for part in z.split(100000)]).double().numpy()

    return Model(lambda x: 1 / (1 + np.exp(-margin(x))), margin, encoder=encoder, head=head, scaler=scaler)


def fine_tune(encoder, scaler, x, y, weight, seed, env=None, augment=None, extra_loss=None, freeze_encoder=False, lr_encoder=None):
    """A new output layer on a copy of `encoder`. Loss weighted by class and `weight`.

    augment(epoch, margin) -> x replaces the inputs of an epoch; extra_loss(loss_per_row, env) adds a term to a batch's loss.
    """
    cfg = SETTINGS["fine_tune"]
    encoder = copy.deepcopy(encoder)
    head = pretraining.new_layer(lambda: torch.nn.Linear(SETTINGS["encoder"]["hidden"], 1), seed)
    model = _net_model(encoder, head, scaler)
    if not len(y):
        return model
    share = np.array([weight[y == c].sum() for c in (0, 1)])
    per_class = share.sum() / (2 * share) if (share > 0).all() else np.ones(2)
    w = torch.from_numpy(np.asarray(weight * per_class[y], np.float32))
    target = torch.from_numpy(np.asarray(y, np.float32))
    groups = None if env is None else torch.from_numpy(np.asarray(env))
    z = torch.from_numpy(scaler(x))
    parts = [dict(params=head.parameters(), lr=cfg["lr_head"])]
    if not freeze_encoder:
        parts.append(dict(params=encoder.parameters(), lr=cfg["lr_encoder"] if lr_encoder is None else lr_encoder))
    opt = torch.optim.AdamW(parts)
    g = torch.Generator().manual_seed(seed)
    for epoch in range(cfg["epochs"]):
        if augment:
            z = torch.from_numpy(scaler(augment(epoch, model.margin)))
        for rows in torch.randperm(len(z), generator=g).split(cfg["batch"]):
            with torch.set_grad_enabled(not freeze_encoder):
                inner = encoder(z[rows])
            loss_row = torch.nn.functional.binary_cross_entropy_with_logits(head(inner).squeeze(1), target[rows], reduction="none")
            loss = (loss_row * w[rows]).sum() / w[rows].sum()
            if extra_loss:
                loss = loss + extra_loss(loss_row, None if groups is None else groups[rows])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def self_train(fit, rows, unlabelled):
    """Two rounds: label the unlabelled flows the model is sure of, and fit again from scratch with them."""
    cfg = SETTINGS["self_train"]
    model, used = fit(rows), set()
    for _ in range(cfg["rounds"]):
        if len(np.unique(rows.y)) < 2 or not len(unlabelled):
            break
        p = model.probability(unlabelled.x)
        order = np.argsort(p, kind="stable")
        attack = order[::-1][:cfg["per_class"]]
        attack = attack[p[attack] > cfg["high"]]
        normal = order[:cfg["per_class"]]
        normal = normal[p[normal] < cfg["low"]]
        pick = np.r_[attack, normal]
        if not len(pick):
            break
        pseudo = replace(unlabelled.take(pick), y=np.r_[np.ones(len(attack), int), np.zeros(len(normal), int)],
                         w=np.full(len(pick), cfg["weight"] * rows.w.sum() / len(pick)))
        used |= set(pseudo.id.tolist())
        model = fit(Rows.concat(rows, pseudo))
    model.pseudo_ids = used
    return model


def held_out(fit, labels, source, time, check_x=None, seed=0):
    """(scores, true classes) of flows the scoring model did not train on; NaN where no model could be trained.

    With `time`, four slices in time order and each is scored by the ones before it. Without, five folds.
    With no labels, the source check normals.
    """
    if not len(labels):
        scores = fit(training_rows(labels, source)).probability(check_x)
        return scores, np.zeros(len(scores), int)
    scores = np.full(len(labels), np.nan)
    if time is not None:
        slices = np.array_split(np.argsort(time, kind="stable"), CUT["slices"])
        pairs = [(np.concatenate(slices[:i]), slices[i]) for i in range(1, CUT["slices"])]
    elif len(labels) >= CUT["folds"]:
        enough = np.bincount(labels.y, minlength=2).min() >= CUT["folds"]
        folds = (StratifiedKFold if enough else KFold)(CUT["folds"], shuffle=True, random_state=seed)
        pairs = folds.split(labels.x, labels.y)
    else:
        pairs = []
    for train, test in pairs:
        rows = training_rows(labels.take(train), source)
        if len(test) and len(np.unique(rows.y)) == 2:
            scores[test] = fit(rows).probability(labels.x[test])
    return scores, labels.y


def threshold_from(scores, y):
    """The cautious cut of the held-out normal scores, or None with fewer than 104 of them."""
    normal = np.asarray(scores, np.float64)[(np.asarray(y) == 0) & ~np.isnan(scores)]
    if len(normal) < CUT["fewest_normals"]:
        return None
    return load_file("engine", "research/g1_g8_v2/engine.py").cautious_cut(normal, CUT["error"])


def set_threshold(fit, labels, source, time, check_x=None, seed=0):
    if not len(labels) and (source is None or check_x is None):
        return None
    return threshold_from(*held_out(fit, labels, source, time, check_x, seed))

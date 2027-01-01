"""Training for robustness and transfer, and the measurements of G4, G8, G9 and G11.

The 12 traffic-history counts of a flow are never changed by a sensor error or an attack. A measurement takes a list of
(detector, rows) pairs, one per batch, so that every flow is scored by the detector that was current when its batch began.
"""
from dataclasses import replace

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

import measure
import recipe
import train
from paths import SETTINGS, load as load_file
from src.xids import final
from src.xids.features import features, perturb, sensor_error, valid_change

FIRST_STRENGTH, FULL_AT = 1.5, 15        # training attacks start weak and reach full strength at epoch 15
BUDGETS = (10, 50)                       # query budgets of the attack search besides the measured one
NETWORK = "R2"                           # the recipe phase 2 chose: a network without pretraining


def join(p, counts):
    """Model inputs: the 13 flow inputs, then the counts when there are any."""
    x = features(p)
    return x if counts is None else np.c_[x, counts].astype(np.float32)


def _noisy(p, loss, rng):
    return sensor_error(p, SETTINGS["g4"]["timing"], loss, rng)


def _on_odd_epochs(p, epoch, seed):
    if epoch % 2 == 0:
        return p
    return _noisy(p, max(SETTINGS["g4"]["loss"]), np.random.default_rng([seed, epoch, 41]))


def attack_strength(epoch):
    return FIRST_STRENGTH + (SETTINGS["g9"]["strength"] - FIRST_STRENGTH) * min(1.0, (epoch + 1) / FULL_AT)


def attacked(p, counts, y, margin, strength, rng):
    """p with each attack row replaced by the valid change of lowest margin found in `search` tries."""
    q = np.array(p, dtype=float)
    rows = np.flatnonzero(y == 1)
    if not len(rows):
        return q
    original, own = q[rows], None if counts is None else counts[rows]
    best, low = original.copy(), np.array(margin(join(original, own)), dtype=float)
    for _ in range(SETTINGS["g9"]["search"]):
        candidate = perturb(best, strength, rng)
        allowed = valid_change(original, candidate, strength)
        candidate[~allowed] = best[~allowed]
        m = np.asarray(margin(join(candidate, own)), dtype=float)
        better = m < low
        best[better], low[better] = candidate[better], m[better]
    q[rows] = best
    return q


def sensor_augment(p, counts, y, seed):
    return lambda epoch, margin: join(_on_odd_epochs(p, epoch, seed), counts)


def _attack(p, counts, y, seed, epoch, margin):
    return attacked(p, counts, y, margin, attack_strength(epoch), np.random.default_rng([seed, epoch, 43]))


def attack_augment(p, counts, y, seed):
    return lambda epoch, margin: join(_attack(p, counts, y, seed, epoch, margin), counts)


def robust_augment(p, counts, y, seed):
    """Both: attack copies in every epoch, and in odd epochs a sensor error on top of them."""
    return lambda epoch, margin: join(_on_odd_epochs(_attack(p, counts, y, seed, epoch, margin), epoch, seed), counts)


def robust_trainers():
    """The robust variant of a network recipe, as a trainer for recipe.fit_recipes: both changes while it trains."""
    def network(rows, encoder, scaler, seed, lr_encoder):
        return train.fine_tune(encoder, scaler, rows.x, rows.y, rows.w, seed, lr_encoder=lr_encoder,
                               augment=robust_augment(rows.p, rows.counts, rows.y, seed))

    return dict(network=network)


# ---- measurements ---------------------------------------------------------------------------------------------------
def _counts_of(net, rows):
    return None if net.counts is None else net.counts[rows]


def _macro_f1(y, alarm):
    return float(load_file("engine", "research/g1_g8_v2/engine.py").macro_f1(*measure.counts(y, alarm)))


def _alarms(pairs, net, p_of):
    return np.concatenate([fitted.alarm(fitted.model.probability(join(p_of(rows), _counts_of(net, rows))))
                           for fitted, rows in pairs if len(rows)])


def measure_g4(pairs, net, seed):
    """For each packet loss: share of alarms that change, and the macro-F1 lost."""
    rows = np.concatenate([r for _, r in pairs])
    clean = _alarms(pairs, net, lambda r: net.p[r])
    out = []
    for k, loss in enumerate(SETTINGS["g4"]["loss"]):
        rng = np.random.default_rng([seed, k, 47])
        noisy = _alarms(pairs, net, lambda r: _noisy(net.p[r], loss, rng))
        out.append(dict(loss=loss, changed=float((noisy != clean).mean()),
                        f1_drop=_macro_f1(net.y[rows], clean) - _macro_f1(net.y[rows], noisy)))
    return out


def measure_g9(triples, net, seed):
    """triples = (final detector, plain detector, rows). Recall before and after the attack, and the clean macro-F1 lost."""
    cfg = SETTINGS["g9"]
    rows = np.concatenate([r for *_, r in triples])
    batch = np.repeat(np.arange(len(triples)), [len(r) for *_, r in triples])
    robust_alarm = _alarms([(a, r) for a, _, r in triples], net, lambda r: net.p[r])
    plain_alarm = _alarms([(b, r) for _, b, r in triples], net, lambda r: net.p[r])
    f1_drop = _macro_f1(net.y[rows], plain_alarm) - _macro_f1(net.y[rows], robust_alarm)
    attacks = np.flatnonzero(net.y[rows] == 1)
    if not len(attacks):
        return dict(before=None, after=None, f1_drop=f1_drop)
    pick = np.sort(np.random.default_rng([seed, 53]).choice(attacks, min(cfg["flows"], len(attacks)), replace=False))
    found = np.zeros(len(pick), bool)
    kept = {kind: np.zeros(len(pick), bool) for kind in ("score", "decision")}
    for k, (fitted, _, _) in enumerate(triples):
        at = np.flatnonzero(batch[pick] == k)
        if not len(at) or fitted.threshold is None:  # no threshold: these flows are not detected
            continue
        ids = rows[pick[at]]
        counts = _counts_of(net, ids)

        def score(f13):
            return fitted.model.probability(f13 if counts is None else np.c_[f13, counts].astype(np.float32))

        p = np.array(net.p[ids], dtype=float)
        found[at] = fitted.alarm(score(features(p)))
        result = final.attack(p, score, fitted.threshold, cfg["strength"], [*BUDGETS, cfg["queries"]], seed)
        for kind in kept:
            kept[kind][at] = found[at] & ~result[kind, cfg["queries"]]
    return dict(before=float(found.mean()), after=float(min(v.mean() for v in kept.values())), f1_drop=f1_drop)


# ---- G11, joint loss ------------------------------------------------------------------------------------------------
def environments(rows):
    """Source against target when there are source rows; otherwise four slices in time (a network is sorted by time)."""
    if (rows.id == -1).any():
        return (rows.id >= 0).astype(int)
    env = np.empty(len(rows), int)
    env[np.argsort(rows.id, kind="stable")] = np.arange(len(rows)) * SETTINGS["threshold"]["slices"] // len(rows)
    return env


def joint_loss(weight):
    """weight times the variance of the mean loss of the environments in a batch."""
    def extra(loss_per_row, env):
        means = torch.stack([loss_per_row[env == e].mean() for e in torch.unique(env)])
        return weight * means.var(unbiased=False)

    return extra


def _doubled(weight):
    """A trainer that repeats the rows and, with a weight, adds the joint loss."""
    def network(rows, encoder, scaler, seed, lr_encoder):
        r = train.Rows.concat(*[rows] * SETTINGS["g11"]["repeat"])
        extra = None if weight is None else joint_loss(weight)
        return train.fine_tune(encoder, scaler, r.x, r.y, r.w, seed, env=environments(r), extra_loss=extra,
                               lr_encoder=lr_encoder)

    return dict(network=network)


def fit_g11(data):
    """plain (the recipe), joint, and control (the rows and epochs of joint without its extra loss)."""
    trainers = dict(plain=None, joint=_doubled(SETTINGS["g11"]["joint_weight"]), control=_doubled(None))
    return {name: recipe.fit_recipes([NETWORK], data, t)[NETWORK][0] for name, t in trainers.items()}


# ---- G8, feature choice ---------------------------------------------------------------------------------------------
def kept_columns(source_x, source_y, x, y):
    """Columns that tell attack from normal, the same way round, in the source rows and in the labelled rows."""
    if len(np.unique(source_y)) < 2 or len(np.unique(y)) < 2:
        return []
    least, kept = SETTINGS["g8"]["agreement_min"], []
    for j in range(x.shape[1]):
        a, b = roc_auc_score(source_y, source_x[:, j]) - 0.5, roc_auc_score(y, x[:, j]) - 0.5
        if round(float(min(abs(a), abs(b))) - least, 9) >= 0 and a * b > 0:
            kept.append(j)
    return kept


def _forest_alarm(data, x, columns):
    """Alarms of a small forest on these columns, with its own threshold by the usual rule."""
    if not columns:
        return np.zeros(len(x), bool)

    def cut(rows):
        return replace(rows, x=rows.x[:, columns])

    def fit(rows):
        if len(np.unique(rows.y)) < 2:
            return train.constant(rows.y[0] if len(rows) else 0)
        forest = RandomForestClassifier(SETTINGS["g8"]["trees"], min_samples_leaf=SETTINGS["forest"]["min_leaf"],
                                        class_weight="balanced", n_jobs=1,
                                        random_state=data.seed).fit(rows.x, rows.y, sample_weight=rows.w)
        return train.Model(lambda z: forest.predict_proba(z)[:, 1], lambda z: forest.predict_proba(z)[:, 1] - 0.5)

    labels, source = cut(data.labels), cut(data.source)
    model = fit(train.training_rows(labels, source))
    check = None if data.check_x is None else data.check_x[:, columns]
    fitted = train.Fitted(model, train.set_threshold(fit, labels, source, data.time, check, data.seed))
    return fitted.alarm(model.probability(x[:, columns]))


def _f1_of(tp, fp, tn, fn):
    with np.errstate(invalid="ignore"):
        attack = np.nan_to_num(2 * tp / (2 * tp + fp + fn))
        normal = np.nan_to_num(2 * tn / (2 * tn + fn + fp))
    return (attack + normal) / 2


def interval(y, a, b, seed):
    """95% interval of macro-F1(a) - macro-F1(b), drawing the eight cells of label x alarm a x alarm b."""
    cells = np.bincount(4 * np.asarray(y, int) + 2 * a + b, minlength=8)
    rng = np.random.default_rng([seed, 59])
    d = rng.multinomial(cells.sum(), cells / cells.sum(), size=SETTINGS["g8"]["bootstrap"]).astype(float)
    of_a = _f1_of(d[:, 6] + d[:, 7], d[:, 2] + d[:, 3], d[:, 0] + d[:, 1], d[:, 4] + d[:, 5])
    of_b = _f1_of(d[:, 5] + d[:, 7], d[:, 1] + d[:, 3], d[:, 0] + d[:, 2], d[:, 4] + d[:, 6])
    low, high = np.percentile(of_a - of_b, [2.5, 97.5])
    return float(low), float(high)


def measure_g8(batches, net, seed):
    """batches = (RunData, rows). Forests on the chosen columns and on all of them; `kept` is the last batch's choice."""
    chosen, every, kept = [], [], []
    for data, rows in batches:
        kept = kept_columns(data.source.x, data.source.y, data.labels.x, data.labels.y)
        x = join(net.p[rows], _counts_of(net, rows))
        chosen.append(_forest_alarm(data, x, kept))
        every.append(_forest_alarm(data, x, list(range(x.shape[1]))))
    y = net.y[np.concatenate([rows for _, rows in batches])]
    chosen, every = np.concatenate(chosen), np.concatenate(every)
    low, high = interval(y, chosen, every, seed)
    return dict(kept=[int(j) for j in kept], f1_chosen=_macro_f1(y, chosen), f1_all=_macro_f1(y, every), low=low, high=high)

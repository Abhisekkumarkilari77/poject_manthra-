"""The pass mark of each gap. Fixed before any real label is read.

Each mark takes the run records of one label arm and a scope: "form" (CIC and UNSW) or the name of a test network, whose six
runs then stand for both the within and the cross runs. It returns passed (None when a run could not be tested), weak, count
(how many runs or groups meet it) and needed.
"""
import math
from fractions import Fraction

import numpy as np

from paths import SETTINGS, load as load_file

class Untestable(Exception):
    """A run without a result in this arm: the mark is neither passed nor failed."""


def mark(judge):
    def judged(runs, scope):
        try:
            return judge(runs, scope)
        except Untestable:
            return dict(passed=None, weak=False, count=0, needed=0)

    return judged


SEEDS = SETTINGS["seeds"]
WITHIN, CROSS = ("cic", "unsw"), ("cic2unsw", "unsw2cic")
BOTH = ("final", "forest")


def _check(runs, scope, settings, detectors):
    """Exactly the runs the mark names. `detectors` is None for a mark that is judged for one detector at a time."""
    settings = settings if scope == "form" else (scope,)
    if detectors is None:
        detectors = tuple({r["detector"] for r in runs})
        assert len(detectors) == 1, "one detector at a time"
    want = sorted((s, d, k) for s in settings for d in detectors for k in SEEDS)
    assert sorted((r["setting"], r["detector"], r["seed"]) for r in runs) == want, "not the runs this mark names"
    if not all(r.get("testable", True) for r in runs):
        raise Untestable
    return settings, detectors


def _result(count, needed, weak=False):
    passed = count >= needed
    return dict(passed=passed, weak=bool(passed and weak), count=count, needed=needed)


def _every(runs, ok, weak=False):
    return _result(sum(bool(ok(r)) for r in runs), len(runs), weak)


def _at_least(x, limit):
    return x is not None and round(float(x) - limit, 9) >= 0  # NaN compares False


def _at_most(x, limit):
    return x is not None and round(limit - float(x), 9) >= 0


def _g1_counts(tp, fp, tn, fn):
    m = SETTINGS["g1"]
    if tp + fn == 0 or fp + tn == 0:
        return False
    return Fraction(tp, tp + fn) >= Fraction(str(m["recall"])) and Fraction(fp, fp + tn) <= Fraction(str(m["false_alarms"]))


@mark
def g1(runs, scope):
    _check(runs, scope, CROSS, ("final",))
    macro = load_file("engine", "research/g1_g8_v2/engine.py").macro_f1

    def ok(r):
        a = r["g1"]
        full = (a["tp"], a["fp"], a["tn"], a["fn"])
        return _g1_counts(*full) and macro(*full) > macro(*a["z"])

    copies_matter = any(not _g1_counts(*r["g1"]["no_copies"]) for r in runs)
    hosts_enough = all(_at_least(r["g1"]["host_recall"], SETTINGS["g1"]["recall"]) for r in runs)
    return _every(runs, ok, weak=copies_matter or hosts_enough)


def _share(runs, name):
    part, whole = SETTINGS[name]["share"]
    return math.ceil(part * len(runs) / whole)


@mark
def g2(runs, scope):
    _check(runs, scope, WITHIN + CROSS, None)
    return _result(sum(r["g2"]["high"] < 0 for r in runs), _share(runs, "g2"))


@mark
def g3(runs, scope):
    _check(runs, scope, WITHIN, None)
    m = SETTINGS["g3"]
    accepted = [r["g3"] for r in runs if r["g3"]["accepted"]]
    breach = any(not (_at_most(a["miss"], m["miss"]) and _at_most(a["false_alarm"], m["false_alarm"])) for a in accepted)
    count = sum(_at_least(a["coverage"], m["coverage"]) for a in accepted)
    got = _result(count, _share(runs, "g3"))
    if breach:
        got["passed"] = False
    return got


@mark
def g4(runs, scope):
    _check(runs, scope, WITHIN, BOTH)
    m = SETTINGS["g4"]
    return _every(runs, lambda r: len(r["g4"]) == len(m["loss"]) and all(
        _at_most(c["changed"], m["changed"]) and _at_most(c["f1_drop"], m["f1_drop"]) for c in r["g4"]))


@mark
def g5(runs, scope):
    settings, detectors = _check(runs, scope, WITHIN, BOTH)
    m = SETTINGS["g5"]
    groups = [[r for r in runs if r["setting"] == s and r["detector"] == d] for s in settings for d in detectors]

    def meets(signal, group):
        mean = {k: np.mean([r["g5"][signal][k] for r in group]) for k in ("auroc", "wrong", "correct")}
        return _at_least(mean["auroc"], m["auroc"]) and _at_least(mean["wrong"], m["wrong"]) and _at_most(mean["correct"], m["correct"])

    count = {signal: sum(meets(signal, g) for g in groups) for signal in ("shap", "entropy")}
    best = max(count.values())
    return _result(best, len(groups), weak=count["shap"] < len(groups))


@mark
def g6(runs, scope):
    _check(runs, scope, WITHIN, None)
    m = SETTINGS["g6"]
    return _every(runs, lambda r: _at_least(r["g6"]["time_saved"], m["time_saved"])
                  and _at_least(r["g6"]["errors_explained"], m["errors_explained"]))


@mark
def g7(runs, scope):
    _check(runs, scope, WITHIN + CROSS, BOTH)
    return _every(runs, lambda r: r["g7"]["violations"] == 0)


@mark
def g8(runs, scope):
    _check(runs, scope, CROSS, ("final",))
    return _every(runs, lambda r: r["g8"]["kept"] and r["g8"]["f1_chosen"] > r["g8"]["f1_all"] and r["g8"]["low"] > 0)


@mark
def g9(runs, scope):
    _check(runs, scope, WITHIN, ("final",))
    m = SETTINGS["g9"]
    return _every(runs, lambda r: _at_least(r["g9"]["after"], m["recall_after"]) and _at_most(r["g9"]["f1_drop"], m["f1_drop"]))


@mark
def g10(runs, scope):
    _check(runs, scope, WITHIN, BOTH)
    m = SETTINGS["g10"]
    as_well = any(all(_at_most(r["g10"][k], m["f1_gap"]) for r in runs) for k in ("never_gap", "second_gap"))
    return _every(runs, lambda r: _at_most(r["g10"]["f1_gap"], m["f1_gap"]) and _at_most(r["g10"]["alarm_share"], m["alarm_share"]),
                  weak=as_well)


@mark
def g11(runs, scope):
    settings, _ = _check(runs, scope, WITHIN + CROSS, ("final",))
    m = SETTINGS["g11"]
    count = 0
    for s in settings:
        group = [r["g11"] for r in runs if r["setting"] == s]
        plain, joint, control = (np.mean([g[k] for g in group]) for k in ("plain", "joint", "control"))
        if s in WITHIN:
            count += _at_most(plain - joint, m["within_loss"])
        else:
            count += _at_least(joint - plain, m["cross_gain"]) and round(float(joint - control), 9) > 0
    return _result(int(count), len(settings))


def verdict(passed_time, passed_whole):
    if passed_time:
        return "Filled"
    return "Filled, whole period only" if passed_whole else "Not filled"

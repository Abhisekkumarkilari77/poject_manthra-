import copy

import pytest

SEEDS = [11, 22, 42, 101, 202, 303]
WITHIN, CROSS = ["cic", "unsw"], ["cic2unsw", "unsw2cic"]


def good():
    """A record that passes every mark."""
    return dict(testable=True,
                g1=dict(tp=80, fn=20, fp=5, tn=95, no_copies=[80, 5, 95, 20], host_recall=0.1, z=[10, 5, 95, 90]),
                g2=dict(diff=-0.01, low=-0.02, high=-0.001), g3=dict(accepted=True, coverage=0.5, miss=0.10, false_alarm=0.05),
                g4=[dict(loss=0.01, changed=0.02, f1_drop=0.01), dict(loss=0.05, changed=0.0, f1_drop=0.0)],
                g5=dict(shap=dict(auroc=0.8, wrong=0.8, correct=0.2), entropy=dict(auroc=0.9, wrong=0.9, correct=0.1)),
                g6=dict(time_saved=0.5, errors_explained=0.8), g7=dict(violations=0),
                g8=dict(kept=[0, 1], f1_chosen=0.9, f1_all=0.8, low=0.001, high=0.2), g9=dict(before=0.9, after=0.70, f1_drop=0.01),
                g10=dict(f1_gap=0.01, alarm_share=0.5, never_gap=0.2, second_gap=0.2), g11=dict(plain=0.80, joint=0.81, control=0.80))


def runs(settings, detectors=("final",), seeds=SEEDS):
    out = [dict(good(), setting=s, detector=d, arm="T", seed=k) for s in settings for d in detectors for k in seeds]
    for r in out:
        if r["setting"] in WITHIN:
            r["g11"] = dict(plain=0.80, joint=0.79, control=0.70)
    return out


BOTH = ("final", "forest")
INPUT = {"g1": runs(CROSS), "g2": runs(WITHIN + CROSS), "g3": runs(WITHIN), "g4": runs(WITHIN, BOTH), "g5": runs(WITHIN, BOTH),
         "g6": runs(WITHIN), "g7": runs(WITHIN + CROSS, BOTH), "g8": runs(CROSS), "g9": runs(WITHIN), "g10": runs(WITHIN, BOTH),
         "g11": runs(WITHIN + CROSS)}


def mark(name, change=None, which=slice(0, 1), scope="form"):
    import marks
    data = copy.deepcopy(INPUT[name])
    for r in data[which]:
        change(r) if change else None
    return getattr(marks, name)(data, scope)


@pytest.mark.parametrize("name", list(INPUT))
def test_all_good_passes(name):
    got = mark(name)
    assert got["passed"] is True and got["weak"] is False and got["count"] >= got["needed"] > 0


@pytest.mark.parametrize("name", list(INPUT))
def test_missing_run_raises(name):
    import marks
    with pytest.raises(AssertionError):
        getattr(marks, name)(INPUT[name][1:], "form")


@pytest.mark.parametrize("name, key, value", [
    ("g1", "tp", 7999), ("g1", "fp", 6), ("g1", "z", [80, 5, 95, 20]),
    ("g4", "changed", 0.0201), ("g4", "f1_drop", 0.0101), ("g6", "time_saved", 0.499), ("g6", "errors_explained", 0.799),
    ("g7", "violations", 1), ("g8", "low", 0.0), ("g8", "kept", []), ("g9", "after", 0.699), ("g9", "f1_drop", 0.0101),
    ("g10", "f1_gap", 0.0101), ("g10", "alarm_share", 0.501)])
def test_just_over_the_limit_fails(name, key, value):
    def change(r):
        part = r[name][0] if name == "g4" else r[name]
        if key == "tp":
            part.update(tp=7999, fn=2001)
        else:
            part[key] = value

    assert mark(name, change)["passed"] is False


@pytest.mark.parametrize("name, key", [("g2", "high"), ("g6", "time_saved"), ("g9", "after")])
def test_nan_does_not_pass(name, key):
    nan = float("nan")
    assert mark(name, lambda r: r[name].update({key: nan}), slice(None))["passed"] is False


def test_g1_absent_class_fails():
    assert mark("g1", lambda r: r["g1"].update(tp=0, fn=0))["passed"] is False


def test_g2_needs_18_of_24():
    worse = lambda r: r["g2"].update(high=0.0)
    assert mark("g2", worse, slice(0, 6))["passed"] is True
    assert mark("g2", worse, slice(0, 7))["passed"] is False


def test_g3_counts_acceptances_and_breaches():
    refuse = lambda r: r["g3"].update(accepted=False)
    assert mark("g3", refuse, slice(0, 2))["passed"] is True
    assert mark("g3", refuse, slice(0, 3))["passed"] is False
    assert mark("g3", lambda r: r["g3"].update(miss=0.11))["passed"] is False
    assert mark("g3", lambda r: r["g3"].update(false_alarm=float("nan")))["passed"] is False


def test_g5_entropy_only_is_weak():
    got = mark("g5", lambda r: r["g5"]["shap"].update(auroc=0.5), slice(None))
    assert got["passed"] is True and got["weak"] is True
    both = mark("g5", lambda r: [r["g5"][k].update(auroc=0.5) for k in ("shap", "entropy")], slice(None))
    assert both["passed"] is False


def test_g1_weak_cases():
    assert mark("g1", lambda r: r["g1"].update(no_copies=[10, 5, 95, 90]))["weak"] is True
    assert mark("g1", lambda r: r["g1"].update(host_recall=0.8), slice(None))["weak"] is True
    assert mark("g1", lambda r: r["g1"].update(host_recall=0.8))["weak"] is False
    assert mark("g1", lambda r: r["g1"].update(host_recall=None), slice(None))["weak"] is False


def test_g10_weak_when_never_retraining_does_as_well():
    got = mark("g10", lambda r: r["g10"].update(never_gap=0.0), slice(None))
    assert got["passed"] is True and got["weak"] is True


def test_g11_needs_gain_and_control_in_each_direction():
    one = slice(12, 18)  # the six seeds of one cross direction
    assert mark("g11", lambda r: r["g11"].update(joint=0.809), one)["passed"] is False
    assert mark("g11", lambda r: r["g11"].update(control=0.81), one)["passed"] is False
    assert mark("g11", lambda r: r["g11"].update(joint=0.78), slice(0, 6))["passed"] is False  # within loss 0.02


def test_untestable_run_gives_none():
    assert mark("g1", lambda r: r.update(testable=False))["passed"] is None


def test_test_network_scope():
    import marks
    six = runs(["nidd"])
    assert marks.g2(six, "nidd")["needed"] == 5 and marks.g3(six, "nidd")["needed"] == 5
    assert marks.g1(six, "nidd")["needed"] == 6
    assert marks.g11(six, "nidd")["passed"] is True  # gain and control only: no within runs there


def test_verdicts():
    import marks
    assert marks.verdict(True, False) == "Filled"
    assert marks.verdict(False, True) == marks.verdict(None, True) == "Filled, whole period only"
    assert marks.verdict(False, False) == marks.verdict(None, False) == "Not filled"


def test_untestable_record_with_no_measures():
    import marks
    empty = [dict(setting=r["setting"], detector=r["detector"], seed=r["seed"], arm="T", testable=False) for r in INPUT["g1"]]
    assert marks.g1(empty, "form")["passed"] is None

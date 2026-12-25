import sys

import numpy as np
import pytest

from src.xids import data
from src.xids.final import dev_labels, groups, is_holdout
from src.xids.recovery import calibration as C
from src.xids.recovery import drift_policy as D
from src.xids.recovery import feature_alignment as A
from src.xids.recovery import partitions as P
from src.xids.recovery import risk_fusion as R
from src.xids.recovery.adaptation import FewLabel, coral
from src.xids.risk import aurc

sys.path.insert(0, str(data.ROOT / "scripts"))


@pytest.mark.parametrize("name", ["cic", "unsw"])
def test_parts_share_no_group_and_no_holdout_label(name):
    g = groups(name)
    lab, y = P.label_rows(name, 11, 500, "random", 0)
    cohort = [np.unique(g[r]) for r in (lab, P.eval_rows(name, "inner", 11), P.eval_rows(name, "outer", 11), np.flatnonzero(is_holdout(name)), P.source_rows(name, 11))]
    assert all(len(np.intersect1d(a, b)) == 0 for i, a in enumerate(cohort) for b in cohort[:i])
    assert (dev_labels(name)[is_holdout(name)] == -1).all() and set(y) <= {0, 1}


def test_label_budget_is_exact_and_repeatable():
    for attacks in (250, 50, "random"):
        a, y = P.label_rows("cic", 22, 500, attacks, 1)
        assert len(np.unique(a)) == 500 and (a == P.label_rows("cic", 22, 500, attacks, 1)[0]).all()
        assert attacks == "random" or y.sum() == attacks


def test_bound_and_ties():
    assert C.upper_bound(0, 100, .95) == pytest.approx(1 - .05 ** .01)
    assert C.upper_bound(5, 5, .95) == 1
    k = C.allowed(400, "bound", .95)
    assert C.upper_bound(k, 400, .95) <= .05 < C.upper_bound(k + 1, 400, .95)
    assert C.threshold(np.zeros(20), "bound", .95) is None  # too few flows for any promise
    assert C.threshold([], "quantile", .04) is None
    for s in (np.arange(100.), np.ones(100), np.r_[np.ones(50), np.zeros(50)]):
        assert (s >= C.threshold(s, "quantile", .04)).sum() <= 4


def test_balanced_cut_separates():
    assert .4 < C.balanced_cut([0, 0, 1, 1], [.1, .4, .6, .9]) < .6


def test_few_label_methods_run_and_need_both_classes():
    rng = np.random.default_rng(0)
    y, ys = np.r_[np.ones(20, int), np.zeros(60, int)], rng.integers(0, 2, 300)
    x, xs = rng.normal(size=(80, 4)) + y[:, None], rng.normal(size=(300, 4)) + ys[:, None]
    for m in ("pooled", "head", "weighted", "coral", "ensemble", "target_only"):
        f = FewLabel(m, 0, prior=lambda v: v[:, :1]).fit(x, y, xs, ys, unlabelled=rng.normal(size=(200, 4)))
        assert f.oof[y == 1].mean() > f.oof[y == 0].mean() and (f.score(x) == f.score(x)).all()
    with pytest.raises(ValueError):
        FewLabel("pooled", 0).fit(x, np.zeros(80, int), xs, ys)


def test_coral_moves_moments():
    rng = np.random.default_rng(1)
    t = rng.normal(size=(5000, 3)) * [1, 2, 3] + 4
    z = coral(rng.normal(size=(5000, 3)), t)
    assert np.allclose(z.mean(0), t.mean(0)) and np.allclose(np.cov(z.T), np.cov(t.T), atol=.05)


def counts(f):
    """Counts where every model has error rate f(model, window)."""
    c = np.zeros((6, 6, 4))
    for m in range(6):
        for t in range(m, 6):
            e = f(m, t)
            c[m, t] = [100 * (1 - e), 100 * e, 100 * e, 100 * (1 - e)]
    return c


def test_policy_without_drift_and_with_drift():
    quiet, no = counts(lambda m, t: .1), np.zeros(6, bool)
    alarms, used = D.simulate(quiet, quiet, no, no, np.full(6, .1), ["benefit", "error"], .01)
    assert not alarms.any() and not used.any()
    drift = counts(lambda m, t: .1 if m >= 3 or t < 2 else .4)
    alarms, used = D.simulate(drift, drift, no, no, np.full(6, .1), ["benefit"], .01)
    assert alarms.tolist() == [False, False, False, True, False] and used.tolist() == [0, 0, 0, 0, 4, 4]
    assert D.simulate(drift, drift, no, no, np.full(6, .1), ["benefit"], .01, deploy="evaluated")[1].tolist() == [0, 0, 0, 0, 3, 3]
    assert D.simulate(drift, drift, no, no, np.full(6, .1), ["error"])[0].tolist()[:3] == [False, False, True]


def test_policy_never_uses_the_future_and_keeps_the_alarm_budget():
    rng, every, no = np.random.default_rng(0), np.ones(6, bool), np.zeros(6, bool)
    c = counts(lambda m, t: rng.uniform(.05, .4))
    changed = c.copy()
    changed[:, 4:] = 1
    kw = dict(use=["benefit", "error"], effect=.0)
    a, b = D.simulate(c, c, no, no, np.full(6, .1), **kw)[0], D.simulate(changed, changed, no, no, np.full(6, .1), **kw)[0]
    assert (a[:4] == b[:4]).all()
    assert D.simulate(c, c, every, no, np.zeros(6), ["existing"], bucket=True)[0].mean() <= .5


def test_curve_equals_aurc_and_a_tie_is_no_win():
    rng = np.random.default_rng(0)
    risk, wrong = rng.integers(0, 20, 500) / 20, rng.integers(0, 2, 500)
    w = np.bincount(rng.integers(0, 500, 500), minlength=500)
    assert R.Curve(risk, wrong)(w) == pytest.approx(aurc(risk, wrong, weight=w))
    lo, hi = R.compare(risk, risk, wrong, 50, 0)
    assert not hi < 0 and not lo > 0
    assert R.compare(wrong + 0., risk, wrong, 50, 0)[1] < 0


def test_single_signal_keeps_source_choice_without_errors():
    s = np.random.default_rng(0).random((100, 3))
    assert R.best_single(s, np.zeros(100, int), 2) == 2


def test_selectors_drop_a_feature_that_flips():
    rng = np.random.default_rng(0)
    ys, y = rng.integers(0, 2, 5000), np.r_[np.ones(50, int), np.zeros(50, int)]
    xs = np.c_[ys + rng.normal(size=5000) * .3, ys + rng.normal(size=5000) * .3]
    x = np.c_[y + rng.normal(size=100) * .3, -y + rng.normal(size=100) * .3]
    for f in A.SELECTORS.values():
        assert f(xs, ys, x, y, 0).tolist() == [0]


def test_original_statuses_do_not_change():
    import pandas as pd
    t = pd.read_csv(data.OUT / "summary/gaps.csv").set_index("id").status
    assert t[["G1", "G2", "G8", "G10"]].tolist() == ["Not filled", "Not filled", "Partly filled", "Partly filled"]
    r = pd.read_csv(data.OUT / "recovery_v1/tables/gap_matrix.csv").set_index("gap")
    assert r.confirmation.str.startswith("blocked").all() and r.development_target.to_dict() == dict(G1="met", G10="met", G2="missed", G8="met")


def test_choice_follows_the_written_rule_and_cannot_be_repeated():
    import json

    import pandas as pd
    import run_xids_recovery as S
    c, t = json.loads(S.FROZEN.read_text()), S.TABLES
    g1 = pd.read_csv(t / "g1_inner.csv", dtype={"attacks": str})
    assert g1[(g1.attacks == "random") & (g1.runs_passed == 12)].iloc[0][["policy", "value"]].tolist() == [c["g1"]["policy"], c["g1"]["value"]]
    assert pd.read_csv(t / "g2_inner.csv").candidate[0] == c["g2"]["candidate"]
    for f in (S.choose, lambda: S.outer("g1", 1)):
        with pytest.raises(SystemExit):
            f()


def test_locked_files_are_unchanged():
    from audit_xids_recovery import verify
    n, changed = verify()
    assert n == 267 and not changed

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core  # noqa: E402
import campaign as run  # noqa: E402


def flows(n=600, seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    x = rng.normal(size=(n, 13)).astype(np.float32) + shift
    x[:, 0] += 3 * y
    return x, y


def test_plan_is_the_approved_one():
    run.check_plan()


@pytest.mark.parametrize("target", core.NETWORKS)
def test_target_is_never_a_source(target):
    assert target not in core.sources_for(target) and len(core.sources_for(target)) == 5


def test_consistent_direction_rule():
    d = np.full((5, 13), 0.1)
    d[0, 1] = -0.1            # one against four: kept
    d[:2, 2:] = -0.1          # two against three: dropped
    d[:, 5] = -0.2            # always towards normal: kept
    assert core.consistent(d) == [0, 1, 5]
    d[:2, :] = -0.1
    d[2:, :] = 0.1
    assert len(core.consistent(d)) == 3


def test_scaling_ignores_labels_and_keeps_flags():
    x, _ = flows(shift=7)
    z = core.scaled(x, core.reference(x))
    assert np.allclose(np.median(z[:, :11], axis=0), 0, atol=1e-5) and (z[:, 11:] == x[:, 11:]).all()


@pytest.mark.parametrize("novelty", [False, True])
def test_detector_learns_and_needs_enough_normals(novelty):
    (x, y), source, (xt, yt) = flows(300, 1), flows(600, 2), flows(600, 3)
    d, cut = core.fit_labelled(x, y, source, range(13), novelty, 11)
    assert ((d.score(xt) >= cut) == yt).mean() > 0.8
    few = np.r_[np.flatnonzero(y == 1), np.flatnonzero(y == 0)[:19]]
    assert core.fit_labelled(x[few], y[few], source, range(13), novelty, 11) is None


def test_replay_never_uses_labels_of_scored_flows(monkeypatch):
    x, y = flows(4000, 4)
    start = np.arange(4000) * 60.0
    t = dict(x=x, y=y, start=start, available=start, lane=np.arange(4000) % 4 == 0)
    monkeypatch.setattr(run.c1, "settings", lambda trees: dict(warmup=1000, block=500, delay=3600, budget=500))
    source, valid = flows(600, 5), flows(600, 6)
    a = run.replay(t, 11, source, valid, range(13), True, False)
    assert t["lane"][a["queried"]].all() and not t["lane"][a["ids"]].any() and len(a["queried"]) <= 500
    flipped = dict(t, y=np.where(t["lane"], y, 1 - y))
    assert (run.replay(flipped, 11, source, valid, range(13), True, False)["alarm"] == a["alarm"]).all()


def test_choice_uses_the_worst_network_and_stop_needs_both():
    rows = [dict(method=m, target=t, macro_f1=v) for m, vs in dict(M1=(.9, .2), M2=(.6, .5), M3=(.6, .5)).items() for t, v in zip("ab", vs)]
    assert run.pick_method(pd.DataFrame(rows))[0] == "M2"
    base = dict(method="M2", arm="labelled")
    d = pd.DataFrame([base | dict(target=t, features=f, recall=.9, fpr=.04, macro_f1=.8 + (f == "chosen") * g)
                      for t, g in zip("abcd", (.02, .02, .02, -.1)) for f in ("all", "chosen")])
    assert run.early_stop(d, "M2")["g1_ok"] and run.early_stop(d, "M2")["g8_ok"]
    d.loc[d.target == "a", "macro_f1"] = .8
    assert not run.early_stop(d, "M2")["g8_ok"]


@pytest.mark.parametrize("name", core.NETWORKS)
def test_every_network_can_be_a_source(name):
    if name in core.EXTERNAL and not (core.DATA / f"{name}.npz").exists():
        pytest.skip("no local data")
    (a, ya), (b, yb) = core.source_sample(name, 11)
    assert a.shape == (5000, 13) and ya.sum() == 2500 and len(yb) == 2500 and yb.sum() == 1250 and np.isfinite(a).all()

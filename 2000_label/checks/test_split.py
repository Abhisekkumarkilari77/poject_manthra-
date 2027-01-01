import csv

import numpy as np
import pytest


def make_net(name="cic", n=60000, minutes=1200, seed=0):
    import tables
    rng = np.random.default_rng(seed)
    timed = name != "hikari"
    return tables.Net(name=name, p=np.zeros((n, 6)), counts=np.zeros((n, 12)) if timed else None, y=(rng.random(n) < 0.3).astype(int),
                      family=np.full(n, "x"), group=rng.integers(0, n // 2, n).astype(np.uint64), sender=np.zeros(n) if timed else None,
                      minute=np.sort(rng.integers(0, minutes, n)) + 1000 if timed else None, row=np.arange(n))


def test_groups_disjoint():
    import split
    net = make_net()
    parts = split.parts(net, 11)
    groups = [set(net.group[parts[k]]) for k in ("lane", "selection", "report")]
    assert all(groups) and not groups[0] & groups[1] and not groups[0] & groups[2] and not groups[1] & groups[2]


def test_warmup_not_scored():
    import split
    parts = split.parts(make_net(), 11)
    assert parts["warmup"].tolist() == list(range(6000))
    assert not set(parts["warmup"]) & set(np.r_[parts["selection"], parts["report"]])


def test_selection_only_on_cic_and_unsw():
    import split
    assert len(split.parts(make_net("unsw"), 11)["selection"]) > 0
    net = make_net("nidd")
    parts = split.parts(net, 11)
    assert len(parts["selection"]) == 0
    assert len(parts["report"]) == ((~np.isin(np.arange(len(net.y)), parts["lane"])) & (np.arange(len(net.y)) >= 6000)).sum()


def test_hikari_parts_by_group():
    import split
    net = make_net("hikari")
    parts = split.parts(net, 11)
    sets = [set(net.group[parts[k]]) for k in ("warmup", "lane", "report")]
    assert all(sets) and not sets[0] & sets[1] and not sets[0] & sets[2] and not sets[1] & sets[2]
    assert abs(len(parts["report"]) / len(net.y) - 0.8) < 0.02


def test_budget_and_steps():
    import split
    net = make_net()
    steps = split.labels_time(net, split.parts(net, 11), 11)
    sizes = [len(s.labelled) for s in steps]
    assert len(steps) == 16 and sizes[0] == 200 and sizes[-1] == 2000 and sizes == sorted(sizes)
    assert all(len(np.unique(s.labelled)) == len(s.labelled) for s in steps)


def test_smaller_budget_scales():
    import split
    net = make_net()
    steps = split.labels_time(net, split.parts(net, 11), 11, budget=500)
    assert len(steps[0].labelled) == 50 and len(steps[-1].labelled) == 500


def test_crowded_minutes_still_get_the_whole_budget():
    import split
    net = make_net("nidd")  # two minutes hold two thirds of the flows, so there are fewer than 16 batches
    net.minute = np.r_[np.linspace(0, 299, 10000), np.full(20000, 500), np.full(20000, 600), np.linspace(700, 1200, 10000)].astype(int)
    steps = split.labels_time(net, split.parts(net, 11), 11)
    assert len(steps) < 16 and len(steps[-1].labelled) == 2000


def test_arrival_and_lane():
    import split
    net = make_net()
    parts = split.parts(net, 11)
    ready = (net.minute + 1) * 60.0 + 60  # cic
    for s in split.labels_time(net, parts, 11):
        assert (s.arrived <= s.start).all() and (s.arrived == s.asked + 3600).all()
        assert (ready[s.labelled] <= s.asked).all()
        assert set(s.labelled) <= set(parts["lane"])
        for scored, part in ((s.selection, "selection"), (s.report, "report")):
            assert set(scored) <= set(parts[part]) and (net.minute[scored] * 60.0 >= s.start).all()


def test_short_recording_is_none():
    import split
    net = make_net(minutes=10)
    assert split.labels_time(net, split.parts(net, 11), 11) is None


def test_repeatable_and_seeded():
    import split
    net = make_net()
    parts = split.parts(net, 11)
    a, b = (split.labels_time(net, parts, 11)[-1].labelled for _ in range(2))
    assert np.array_equal(a, b)
    assert not np.array_equal(split.parts(net, 22)["lane"], parts["lane"])
    assert len(split.labels_whole(net, parts, 11)) == 2000
    assert set(split.labels_whole(net, parts, 11)) <= set(parts["lane"])


def test_label_file_columns():
    import paths
    import split
    net = make_net()
    step = split.labels_time(net, split.parts(net, 11), 11)[0]
    path = paths.out("data", "test_labels.csv")
    split.save_labels(path, net, step)
    rows = list(csv.reader(path.open()))
    path.unlink()
    assert rows[0] == ["row", "asked_at", "arrived_at", "label", "family"] and len(rows) == 201
    assert int(rows[1][3]) == net.y[step.labelled[0]]


def test_no_times_means_no_time_order():
    import split
    net = make_net("hikari")
    assert split.labels_time(net, split.parts(net, 11), 11) is None

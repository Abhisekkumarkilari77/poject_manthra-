import numpy as np
import pytest


def synthetic(name, n=12000, minutes=900, seed=0):
    import tables
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    fwd, bwd = rng.poisson(5, n) + 1, rng.poisson(4, n) + 1
    p = np.c_[rng.exponential(2, n), fwd, bwd, fwd * rng.integers(60, 200, n) + y * 4000, bwd * rng.integers(60, 900, n),
              rng.random(n) < 0.3].astype(float)
    timed = name != "hikari"
    return tables.Net(name=name, p=p, counts=rng.integers(0, 5, (n, 12)).astype(np.float32) if timed else None, y=y,
                      family=np.where(y == 1, "x", "-"), group=np.arange(n).astype(np.uint64), sender=None,
                      minute=np.sort(rng.integers(0, minutes, n)) + 1000 if timed else None, row=np.arange(n))


@pytest.fixture
def world(monkeypatch):
    import model
    import recipe
    from paths import SETTINGS
    nets = {n: synthetic(n, seed=i) for i, n in enumerate(("cic", "unsw", "nidd", "hikari"))}

    def encoder_for(seed, width):
        x = np.random.default_rng(1).exponential(100, (500, width)).astype(np.float32)
        return model.new_layer(lambda: model.Encoder(width), seed), model.Scaler().fit(x)

    monkeypatch.setattr(recipe, "load_net", nets.__getitem__)
    monkeypatch.setattr(recipe, "encoder_for", encoder_for)
    monkeypatch.setitem(SETTINGS, "batches", 3)
    monkeypatch.setitem(SETTINGS["forest"], "trees", 20)
    monkeypatch.setitem(SETTINGS["fine_tune"], "epochs", 3)
    return nets


def records(**score):
    import recipe
    return [dict(recipe=r, setting=s, seed=k, macro_f1=score.get(r, 0.5)) for r in recipe.NAMES for s in recipe.CHOOSE_ON
            for k in (11, 22, 42)]


def test_tie_goes_to_first():
    import recipe
    assert recipe.choose(records(R3=0.800, R4=0.804), 0.005) == "R3"
    assert recipe.choose(records(R3=0.800, R4=0.806), 0.005) == "R4"


def test_lowest_setting_counts():
    import recipe
    got = records(R3=0.9, R4=0.8)
    for r in got:
        if r["recipe"] == "R3" and r["setting"] == "cic2unsw":
            r["macro_f1"] = 0.6
    assert recipe.choose(got, 0.005) == "R4"


def test_missing_run_raises():
    import recipe
    with pytest.raises(AssertionError):
        recipe.choose(records()[1:], 0.005)


def test_r5_is_mean(world):
    import recipe
    data = next(iter(recipe.batches("cic2unsw", "T", 11, "selection")))[1]
    got = recipe.fit_recipes(["R1", "R4", "R5"], data)
    a, b, both = (got[n][0].model.probability(data.labels.x) for n in ("R1", "R4", "R5"))
    assert np.allclose(both, (a + b) / 2) and got["R5"][1] == pytest.approx(got["R1"][1] + got["R4"][1])


def test_every_recipe_fits(world):
    import recipe
    got = recipe.run_steps(recipe.NAMES, "cic", "T", 11, "selection")
    assert set(got) == set(recipe.NAMES)
    for s in got.values():
        assert s.testable and len(s.thresholds) == 3 and len(s.rows) == len(s.p) == len(s.alarm) == len(s.batch)


def test_source_rows_are_outside_the_report_part(world):
    import recipe
    import split
    net = world["cic"]
    source, check_x = recipe.source_of(("cic",), 25, 11)
    report = split.parts(net, 11)["report"]
    seen = {tuple(v) for v in source.p}
    assert len(source) == 2000 and len(check_x) == 1000
    assert not seen & {tuple(v) for v in net.p[report]}
    assert (source.id == -1).all()


def test_steps_see_only_released_labels_and_finished_lane_flows(world):
    import recipe
    import split
    net = world["unsw"]
    lane = set(split.parts(net, 11)["lane"])
    for step, data, scored in recipe.batches("unsw", "T", 11, "report"):
        labelled, rest = data.labels.id, data.unlabelled.id
        assert np.array_equal(np.sort(labelled), np.sort(step.labelled)) and np.array_equal(data.labels.y, net.y[labelled])
        assert set(rest) <= lane and not set(rest) & set(labelled) and not set(rest) & set(scored)
        assert ((net.minute[rest] + 1) * 60 <= step.start).all() and (data.unlabelled.y == -1).all()
        assert np.array_equal(data.time, net.minute[labelled])


@pytest.mark.parametrize("setting", ["cic", "cic2unsw"])
def test_selection_only(world, setting):
    import recipe
    import split
    a = recipe.run_steps(["R1"], setting, "T", 11, "selection")["R1"]
    for net in (world["cic"], world["unsw"]):
        net.y[split.parts(net, 11)["report"]] = 7
    b = recipe.run_steps(["R1"], setting, "T", 11, "selection")["R1"]
    assert np.array_equal(a.p, b.p) and np.array_equal(a.alarm, b.alarm) and a.thresholds == b.thresholds


def test_whole_period_and_no_label_arms(world):
    import recipe
    import split
    report = split.parts(world["unsw"], 11)["report"]
    for arm, labels in (("W", 500), ("Z", 0)):
        got = recipe.run_steps(["R1"], "cic2unsw", arm, 11, "report", budget=500)["R1"]
        assert np.array_equal(got.rows, report) and len(got.labelled) == labels and len(got.thresholds) == 1
        assert got.thresholds[0] is not None and got.steps == []


def test_target_without_counts(world):
    import recipe
    got = recipe.run_steps(["R1", "R3"], "hikari", "W", 11, "report", budget=500)
    assert got["R1"].testable and len(got["R3"].p) > 0
    assert recipe.run_steps(["R1"], "hikari", "T", 11, "report")["R1"].testable is False


def test_pseudo_labelled_rows_are_recorded(world):
    import recipe
    import split
    got = recipe.run_steps(["R4"], "cic", "T", 11, "report")["R4"]
    assert got.pseudo_ids <= set(split.parts(world["cic"], 11)["lane"])

import numpy as np
import pytest

from test_recipe import synthetic, world  # noqa: F401  (fixture)


@pytest.fixture
def flows():
    net = synthetic("cic", n=400)
    return net.p, net.counts, net.y


def fewer_bytes_look_attack(x):
    """A stand-in detector: the more forward bytes, the less it looks like an attack."""
    return 12.0 - np.asarray(x, np.float64)[:, 3]


def detector(threshold=0.5, margin=fewer_bytes_look_attack):
    import train

    def probability(x):
        return 1 / (1 + np.exp(-margin(x)))

    return train.Fitted(train.Model(probability, margin), threshold)


def blind():
    """A detector that ignores its inputs."""
    return detector(margin=lambda x: np.where(np.arange(len(x)) % 2 == 0, 1.0, -1.0))


# ---- G4, sensor errors ----------------------------------------------------------------------------------------------
def test_zero_error_changes_nothing(flows, monkeypatch):
    import robust
    from paths import SETTINGS
    p, counts, y = flows
    monkeypatch.setitem(SETTINGS["g4"], "timing", 0.0)
    monkeypatch.setitem(SETTINGS["g4"], "loss", [0.0])
    assert np.array_equal(robust.sensor_augment(p, counts, y, 11)(1, None), robust.join(p, counts))


def test_counts_untouched(flows):
    import robust
    p, counts, y = flows
    augment = robust.sensor_augment(p, counts, y, 11)
    for epoch in range(4):
        x = augment(epoch, None)
        assert x.shape == (len(p), 25) and np.array_equal(x[:, 13:], counts)


def test_every_second_epoch(flows):
    import robust
    p, counts, y = flows
    augment = robust.sensor_augment(p, counts, y, 11)
    clean = robust.join(p, counts)
    assert np.array_equal(augment(0, None), clean) and np.array_equal(augment(2, None), clean)
    assert not np.array_equal(augment(1, None), clean)
    assert not np.array_equal(augment(1, None), augment(3, None))


def test_join_without_counts(flows):
    import robust
    assert robust.join(flows[0], None).shape == (400, 13)


def test_sensor_measure_of_a_blind_detector(world):  # noqa: F811
    import robust
    got = robust.measure_g4([(blind(), np.arange(100, 400)), (blind(), np.arange(0))], world["cic"], 11)
    assert [g["loss"] for g in got] == [0.01, 0.05]
    assert all(g["changed"] == 0 and g["f1_drop"] == 0 for g in got)


# ---- G9, attacker ---------------------------------------------------------------------------------------------------
def test_changes_are_valid(flows):
    import robust
    from src.xids.features import valid_change
    p, counts, y = flows
    q = robust.attacked(p, counts, y, fewer_bytes_look_attack, 5.0, np.random.default_rng(1))
    assert valid_change(p[y == 1], q[y == 1], 5.0).all()
    assert (q[y == 1, 3] > p[y == 1, 3]).any()


def test_only_attacks_changed(flows):
    import robust
    p, counts, y = flows
    q = robust.attacked(p, counts, y, fewer_bytes_look_attack, 5.0, np.random.default_rng(1))
    assert np.array_equal(q[y == 0], p[y == 0])


def test_keeps_the_lowest_margin(flows):
    import robust
    p, counts, y = flows
    q = robust.attacked(p, counts, y, fewer_bytes_look_attack, 5.0, np.random.default_rng(1))
    before = fewer_bytes_look_attack(robust.join(p, counts))
    after = fewer_bytes_look_attack(robust.join(q, counts))
    assert (after <= before).all() and (after[y == 1] < before[y == 1]).any()


def test_counts_follow_rows(flows):
    import robust
    p, counts, y = flows
    seen = []

    def margin(x):
        seen.append(np.array(x[:, 13:]))
        return fewer_bytes_look_attack(x)

    x = robust.attack_augment(p, counts, y, 11)(29, margin)
    assert np.array_equal(x[:, 13:], counts)
    assert seen and all(np.array_equal(c, counts[y == 1]) for c in seen)


def test_attack_strength_grows():
    import robust
    assert robust.attack_strength(0) == pytest.approx(1.5 + 3.5 / 15)
    assert robust.attack_strength(14) == robust.attack_strength(29) == pytest.approx(5.0)


def test_robust_inputs_add_noise_to_attack_copies_on_odd_epochs(flows):
    import robust
    p, counts, y = flows
    augment = robust.robust_augment(p, counts, y, 11)
    clean = robust.join(p, counts)
    even, odd = augment(0, fewer_bytes_look_attack), augment(1, fewer_bytes_look_attack)
    assert np.array_equal(even[y == 0], clean[y == 0]) and not np.array_equal(even[y == 1], clean[y == 1])
    assert not np.array_equal(odd[y == 0], clean[y == 0]) and np.array_equal(odd[:, 13:], counts)


def test_after_not_above_before(world):  # noqa: F811
    import robust
    net = world["cic"]
    got = robust.measure_g9([(detector(), detector(), np.arange(0, 600)), (detector(), detector(), np.arange(600, 900))], net, 11)
    assert 0 <= got["after"] <= got["before"] <= 1 and got["f1_drop"] == 0


def test_no_threshold_detects_nothing(world):  # noqa: F811
    import robust
    good = detector(margin=lambda x: np.asarray(x, np.float64)[:, 3] - 7.6)  # synthetic attacks send more bytes
    got = robust.measure_g9([(detector(None), good, np.arange(600))], world["cic"], 11)
    assert got["before"] == got["after"] == 0 and got["f1_drop"] > 0


def test_attack_without_attack_flows(world):  # noqa: F811
    import robust
    net = world["cic"]
    rows = np.flatnonzero(net.y == 0)[:200]
    got = robust.measure_g9([(detector(), detector(), rows)], net, 11)
    assert got["before"] is None and got["after"] is None


# ---- G11, joint loss ------------------------------------------------------------------------------------------------
def batch_of(setting):
    import recipe
    return next(iter(recipe.batches(setting, "T", 11, "selection")))[1]


def last_batch(setting):
    """All labels have arrived, so a forest has a threshold."""
    import recipe
    return list(recipe.batches(setting, "T", 11, "selection"))[-1][1]


def test_environments_of_source_and_target():
    import robust
    import train
    rows = train.Rows(*(np.zeros(3) if k != "id" else np.array([-1, 5, 2]) for k in ("x", "p", "counts", "y", "w", "id")))
    assert list(robust.environments(rows)) == [0, 1, 1]


def test_environments_are_four_time_slices_within_a_network():
    import robust
    import train
    ids = np.array([70, 10, 50, 30, 80, 20, 60, 40])
    rows = train.Rows(*(np.zeros(8) if k != "id" else ids for k in ("x", "p", "counts", "y", "w", "id")))
    assert list(robust.environments(rows)) == [3, 0, 2, 1, 3, 0, 2, 1]


def test_one_environment_adds_nothing():
    import torch
    import robust
    loss = torch.tensor([0.2, 1.5, 0.7], requires_grad=True)
    assert robust.joint_loss(0.3)(loss, torch.tensor([1, 1, 1])).item() == 0
    assert robust.joint_loss(0.3)(loss, torch.tensor([0, 1, 1])).item() == pytest.approx(0.3 * 0.45 ** 2)


def test_zero_weight_equals_control(world, monkeypatch):  # noqa: F811
    import robust
    from paths import SETTINGS
    monkeypatch.setitem(SETTINGS["g11"], "joint_weight", 0.0)
    data = batch_of("cic2unsw")
    got = robust.fit_g11(data)
    assert set(got) == {"plain", "joint", "control"}
    x = data.unlabelled.x[:200]
    assert np.allclose(got["joint"].model.probability(x), got["control"].model.probability(x))
    assert not np.allclose(got["plain"].model.probability(x), got["control"].model.probability(x))


def test_joint_loss_changes_the_model(world):  # noqa: F811
    import robust
    got = robust.fit_g11(batch_of("cic2unsw"))
    rows = np.random.default_rng(2).permutation(12000)[:200]
    import recipe
    x = recipe.tables.inputs(world["unsw"], rows)
    assert not np.array_equal(got["joint"].model.margin(x), got["control"].model.margin(x))


def test_plain_is_the_recipe(world):  # noqa: F811
    import recipe
    import robust
    data = batch_of("cic2unsw")
    plain = robust.fit_g11(data)["plain"]
    alone = recipe.fit_recipes(["R2"], data)["R2"][0]
    x = data.unlabelled.x[:200]
    assert np.allclose(plain.model.probability(x), alone.model.probability(x)) and plain.threshold == alone.threshold


# ---- G8, feature choice ---------------------------------------------------------------------------------------------
def columns(flips, n=400, seed=3):
    """Flows with one informative column per entry of `flips` (True: attacks have the higher values)."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.5).astype(int)
    x = np.column_stack([rng.random(n) + (y if up else -y) for up in flips])
    return x, y


def test_agreeing_column_kept():
    import robust
    (a, ya), (b, yb) = columns([True, False]), columns([True, False], seed=4)
    assert robust.kept_columns(a, ya, b, yb) == [0, 1]


def test_reversed_column_dropped():
    import robust
    (a, ya), (b, yb) = columns([True, True]), columns([True, False], seed=4)
    assert robust.kept_columns(a, ya, b, yb) == [0]


def test_uninformative_column_dropped():
    import robust
    (a, ya), (b, yb) = columns([True]), columns([True], seed=4)
    noise = np.random.default_rng(9).random((400, 1))
    assert robust.kept_columns(np.c_[a, noise], ya, np.c_[b, noise], yb) == [0]


def test_one_class_keeps_nothing():
    import robust
    a, ya = columns([True])
    assert robust.kept_columns(a, ya, a, np.zeros(400, int)) == []


def test_nothing_kept_fails(world, monkeypatch):  # noqa: F811
    import marks
    import robust
    monkeypatch.setattr(robust, "kept_columns", lambda *a: [])
    net = world["unsw"]
    got = robust.measure_g8([(last_batch("cic2unsw"), np.arange(500))], net, 11)
    assert got["kept"] == [] and got["f1_chosen"] < got["f1_all"]
    runs = [dict(setting=s, detector="final", seed=k, g8=got) for s in marks.CROSS for k in marks.SEEDS]
    assert marks.g8(runs, "form")["passed"] is False


def test_feature_measure(world):  # noqa: F811
    import robust
    net = world["unsw"]
    got = robust.measure_g8([(last_batch("cic2unsw"), np.arange(500))], net, 11)
    assert got["f1_all"] > robust._macro_f1(net.y[:500], np.zeros(500, bool))  # the forest on all columns raises alarms
    assert got["kept"] and got["low"] <= got["f1_chosen"] - got["f1_all"] <= got["high"]


def test_bootstrap_of_equal_alarms_is_zero():
    import robust
    rng = np.random.default_rng(1)
    y, a = rng.integers(0, 2, 300), rng.integers(0, 2, 300).astype(bool)
    assert robust.interval(y, a, a, 11) == (0.0, 0.0)


def test_bootstrap_of_a_better_detector_is_above_zero():
    import robust
    y = np.random.default_rng(1).integers(0, 2, 300)
    low, high = robust.interval(y, y.astype(bool), np.zeros(300, bool), 11)
    assert 0 < low <= high


# ---- the robust variant ---------------------------------------------------------------------------------------------
def test_robust_variant_trains_on_changed_rows(world):  # noqa: F811
    import recipe
    import robust
    data = batch_of("cic2unsw")
    x = data.unlabelled.x[:200]
    plain = recipe.fit_recipes(["R2"], data)["R2"][0].model.probability(x)
    got = recipe.fit_recipes(["R2"], data, robust.robust_trainers())["R2"][0].model.probability(x)
    assert not np.allclose(plain, got)


def test_robust_variant_without_counts(world):  # noqa: F811
    import recipe
    import robust
    got = recipe.run_steps(["R2"], "hikari", "W", 11, "report", budget=500, trainers=robust.robust_trainers())["R2"]
    assert got.testable and len(got.p) > 0

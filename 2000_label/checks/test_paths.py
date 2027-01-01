import pytest


def test_out_inside():
    import paths
    assert paths.out("data", "a.npz").is_relative_to(paths.HERE)
    assert paths.out("data", "a.npz").parent.is_dir()


def test_out_outside():
    import paths
    with pytest.raises(ValueError):
        paths.out("..", "x")


def test_load_by_path():
    import paths
    engine = paths.load("engine", "research/g1_g8_v2/engine.py")
    assert engine.confusion.__name__ == "confusion"
    assert paths.load("engine", "research/g1_g8_v2/engine.py") is engine


def test_settings_numbers():
    import paths
    s = paths.SETTINGS
    assert s["labels"] == 2000 and s["seeds"] == [11, 22, 42, 101, 202, 303]
    assert s["g1"] == {"recall": 0.80, "false_alarms": 0.05}
    assert s["threshold"]["fewest_normals"] == 104

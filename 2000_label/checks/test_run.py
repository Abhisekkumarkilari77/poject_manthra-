import pytest


@pytest.fixture
def run(tmp_path, monkeypatch):
    import run as module
    f = tmp_path / "locked.txt"
    f.write_text("one")
    monkeypatch.setattr(module, "RESULTS", tmp_path)
    monkeypatch.setattr(module, "locked_files", lambda: [f])
    module.file = f
    return module


def test_command_refused_without_lock(run):
    with pytest.raises(SystemExit, match="lock 1 first"):
        run.main(["choose"])
    run.lock(1)
    with pytest.raises(SystemExit, match="lock 2 first"):
        run.main(["choose"])


def test_changed_file_stops(run):
    run.lock(1)
    run.check(1)
    run.file.write_text("two")
    with pytest.raises(SystemExit, match="changed"):
        run.check(1)


def test_lock_is_not_overwritten(run):
    run.lock(1)
    with pytest.raises(FileExistsError):
        run.lock(1)


def test_later_lock_refuses_changed_earlier_file(run):
    run.lock(1)
    run.file.write_text("two")
    with pytest.raises(SystemExit, match="changed"):
        run.lock(2)
    assert not (run.RESULTS / "lock_2.json").exists()


def test_unknown_command(run):
    with pytest.raises(SystemExit, match="usage"):
        run.main(["dance"])


def test_every_input_of_the_lock_exists():
    import run
    names = [p.as_posix() for p in run.locked_files()]
    assert all(p.is_file() for p in run.locked_files())
    for wanted in ("settings.json", "PLAN.md", "code/marks.py", "checks/test_marks.py", "cic.npz", "hikari.npz", "src/xids/features.py"):
        assert any(n.endswith(wanted) for n in names), wanted


def test_hours():
    import run
    assert run.hours({"forest": 7200, "net": 3600, "pretrain": 0}, {"forest": 1.0, "net": 2.0, "pretrain": 5.0}, workers=2) == 2.0

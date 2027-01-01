import json
import shutil

import numpy as np
import pytest

from test_recipe import records, world  # noqa: F401  (fixture)


@pytest.fixture
def stage():
    import paths
    name = "test_phase2"
    folder = paths.out("data", name, "x").parent
    yield name
    shutil.rmtree(folder, ignore_errors=True)


def test_job_records_counts_and_is_not_redone(world, stage):  # noqa: F811
    import paths
    import phase2
    got = phase2.job("cic2unsw", 11, 500, ("R1", "R3"), stage, top="data")
    assert got["setting"] == "cic2unsw" and got["seed"] == 11 and got["budget"] == 500 and 0 < got["labels"] <= 500
    for r in got["recipes"].values():
        assert r["tp"] + r["fp"] + r["tn"] + r["fn"] > 0 and 0 <= r["macro_f1"] <= 1 and r["train_seconds"] > 0
    path = paths.out("data", stage, "cic2unsw_11_500.json")
    assert json.loads(path.read_text()) == got
    path.write_text(json.dumps({"kept": 1}))
    assert phase2.job("cic2unsw", 11, 500, ("R1", "R3"), stage, top="data") == {"kept": 1}


def test_job_saves_the_alarms(world, stage):  # noqa: F811
    import paths
    import phase2
    got = phase2.job("cic", 11, 500, ("R1",), stage, top="data")
    with np.load(paths.out("data", "alarms", f"{stage}_cic_R1_T_11_500.npz")) as z:
        r = got["recipes"]["R1"]
        assert len(z["rows"]) == r["tp"] + r["fp"] + r["tn"] + r["fn"] and z["alarm"].sum() == r["tp"] + r["fp"]
    paths.out("data", "alarms", f"{stage}_cic_R1_T_11_500.npz").unlink()


def test_rates():
    import phase2
    assert phase2.rates(8, 1, 19, 2) == (0.8, 0.05)
    assert phase2.rates(0, 0, 10, 0) == (None, 0.0)


def test_curve_names():
    import phase2
    assert phase2.curve_names("R4") == ("R1", "R4") and phase2.curve_names("R1") == ("R1",)


def test_curve_rows():
    import phase2
    r = dict(tp=8, fp=1, tn=19, fn=2, macro_f1=0.9, train_seconds=3.0)
    jobs = [dict(setting="cic", seed=11, budget=b, recipes={"R1": r, "R3": r, "R4": r}) for b in (2000, 500)]
    got = phase2.curve_rows(jobs, ("R1", "R4"))
    assert [(x["recipe"], x["labels"]) for x in got] == [("R1", 500), ("R1", 2000), ("R4", 500), ("R4", 2000)]
    assert list(got[0]) == ["recipe", "labels", "setting", "seed", "recall", "false_alarms", "macro_f1", "train_seconds"]


def test_summary():
    import phase2
    runs = [dict(setting=r["setting"], seed=r["seed"], budget=2000,
                 recipes={n: dict(macro_f1=0.9 if n == "R3" else 0.5) for n in ("R1", "R2", "R3", "R4", "R5")})
            for r in records() if r["recipe"] == "R1"]
    got = phase2.summary(runs)
    assert got["winner"] == "R3" and got["worst"]["R3"] == pytest.approx(0.9) and set(got["scores"]["R1"]) == {"cic", "unsw", "cic2unsw", "unsw2cic"}

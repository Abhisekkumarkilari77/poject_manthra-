import json
import shutil

import numpy as np
import pytest

from test_recipe import world  # noqa: F401  (fixture)

SETTINGS_RUN = ("cic", "unsw", "cic2unsw", "unsw2cic")


def records(plain=0.80, robust=0.80, **worse):
    return [dict(setting=s, seed=k, plain=dict(macro_f1=plain), robust=dict(macro_f1=worse.get(s, robust)))
            for s in SETTINGS_RUN for k in (11, 22, 42)]


def test_robust_variant_may_lose_one_hundredth():
    import phase3
    got = phase3.decide(records(robust=0.79))
    assert got["variant"] == "robust" and got["drop"]["cic"] == pytest.approx(0.01)


def test_one_setting_beyond_the_limit_keeps_the_recipe():
    import phase3
    assert phase3.decide(records(unsw2cic=0.7899))["variant"] == "plain"


def test_a_better_variant_is_chosen():
    import phase3
    got = phase3.decide(records(robust=0.9))
    assert got["variant"] == "robust" and got["scores"]["robust"]["unsw"] == pytest.approx(0.9)


def test_every_run_is_needed():
    import phase3
    with pytest.raises(AssertionError):
        phase3.decide(records()[1:])


def test_job_records_both_variants_once(world):  # noqa: F811
    import paths
    import phase3
    stage = "test_phase3"
    try:
        got = phase3.job("cic2unsw", 11, stage, top="data")
        assert got["setting"] == "cic2unsw" and got["seed"] == 11
        for variant in ("plain", "robust"):
            r = got[variant]
            assert r["tp"] + r["fp"] + r["tn"] + r["fn"] > 0 and 0 <= r["macro_f1"] <= 1 and len(r["thresholds"]) == 3
            saved = paths.out("data", "alarms", f"{stage}_cic2unsw_{variant}_T_11.npz")
            with np.load(saved) as z:
                assert z["alarm"].sum() == r["tp"] + r["fp"]
            saved.unlink()
        path = paths.out("data", stage, "cic2unsw_11.json")
        assert json.loads(path.read_text()) == got
        path.write_text(json.dumps({"kept": 1}))
        assert phase3.job("cic2unsw", 11, stage, top="data") == {"kept": 1}
    finally:
        shutil.rmtree(paths.out("data", stage, "x").parent, ignore_errors=True)

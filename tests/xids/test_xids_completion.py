"""Checks for the completion study."""
import sys

import numpy as np
import pytest

from src.xids import data
from src.xids.final import MASK, dev_labels, groups, is_holdout, rows

sys.path.insert(0, str(data.ROOT / "scripts"))
import run_xids_completion as R  # noqa: E402


@pytest.mark.parametrize("name", ["cic", "unsw"])
def test_reserve_shares_no_group_with_scored_or_open_flows(name):
    g, r = groups(name), R.reserve(name)
    scored = np.concatenate([rows(name, s)["final"] for s in R.C["seeds"]])
    assert not np.isin(g[r], g[scored]).any()
    assert not np.isin(g[r], g[~is_holdout(name)]).any()
    assert (dev_labels(name)[r] == MASK).all()
    for s in R.C["seeds"][:2]:
        assert np.isin(R.test_rows(name, s), r).all()


def test_labelled_flows_are_open_and_balanced():
    pick, y = R.balanced("unsw", 11, 100, 0)
    assert y.sum() == 50 and np.isin(y, (0, 1)).all() and not is_holdout("unsw")[pick].any()


def test_interval_has_the_right_sign_and_covers_the_difference():
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(0)
    y = (rng.random(20000) < .1).astype(int)
    a, b = np.where(rng.random(20000) < .05, 1 - y, y), np.where(rng.random(20000) < .2, 1 - y, y)
    lo, hi = R.interval(y, a, b, 300, 1)
    assert 0 < lo < f1_score(y, a, average="macro") - f1_score(y, b, average="macro") < hi


def test_labels_stay_closed_without_a_lock(tmp_path):
    from src.utils.leakage import LeakageError
    with pytest.raises(LeakageError):
        R.SealedLabels(data.POOL / "cic_y.npy", name="cic").open(tmp_path / "none.json")


def test_verdict_matches_the_lock_and_the_gap_table():
    import json

    import pandas as pd

    from src.utils.label_vault import file_sha256
    if not (R.HERE / "verdict.csv").exists():
        pytest.skip("run the completion study first")
    for path, digest in json.loads(R.LOCK.read_text())["outputs"].items():
        assert file_sha256(data.ROOT / path) == digest, path
    met = pd.read_csv(R.HERE / "verdict.csv").groupby("gap").met.all()
    assert set(met[met].index) == {"G5", "G6", "G11"}
    status = pd.read_csv(data.OUT / "summary/gaps.csv").set_index("id").status
    assert status["G5"] == status["G11"] == "Not filled"  # a revised claim never changes the original result


def test_the_reserve_cannot_be_opened_twice():
    if (R.HERE / "verdict.csv").exists():
        with pytest.raises(SystemExit):
            R.evaluate()

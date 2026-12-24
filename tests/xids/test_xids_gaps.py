import json

import numpy as np
import pandas as pd
import pytest
import yaml

from src.utils.label_vault import file_sha256
from src.xids import data
from src.xids.features import sensor_error
from src.xids.risk import aurc, data_folds, fit_fusion, fit_policy, policy_rows

G = data.OUT / "gaps"
RULE = yaml.safe_load((data.ROOT / "configs/xids_gaps.yaml").read_text(encoding="utf-8"))
LIMITS = RULE["abstention"]


def test_aurc_orders_good_and_bad_rankings():
    r = np.random.default_rng(0)
    wrong = (r.random(4000) < .2).astype(int)
    good, chance, bad = aurc(wrong, wrong), aurc(r.random(4000), wrong), aurc(-wrong, wrong)
    assert good < .03 < chance < bad and chance == pytest.approx(.2, abs=.03)
    twice = np.full(4000, 2)
    assert aurc(wrong, wrong, weight=twice) == pytest.approx(good, abs=1e-3)


def test_fusion_drops_misleading_signal():
    r = np.random.default_rng(0)
    wrong = (r.random(4000) < .3).astype(int)
    w = fit_fusion(np.column_stack([wrong + r.normal(size=4000), -wrong + r.normal(size=4000)]), wrong)
    assert w[1] == 0 and w.sum() == pytest.approx(1)


def test_policy_respects_limits_or_refuses():
    r = np.random.default_rng(0)
    y, risk = r.integers(0, 2, 6000), r.random(6000)
    h = np.where(risk > .7, 1 - y, y)
    limit = fit_policy(risk, y, h, LIMITS)
    take = risk <= limit
    assert .69 < limit < .76 and (h[take & (y == 1)] == 0).mean() <= LIMITS["maximum_miss_rate"]
    assert fit_policy(risk, y, 1 - y, LIMITS) is None


def test_sensor_error_is_physically_consistent():
    r = np.random.default_rng(0)
    fp, bp = r.integers(1, 80, 4000), r.integers(0, 80, 4000)
    p = np.column_stack([r.exponential(2, 4000), fp, bp, fp * 200, bp * 900, np.zeros(4000)]).astype(float)
    q = sensor_error(p, .05, .05, r)
    assert (q[:, 1:5] <= p[:, 1:5]).all() and (q[:, 1] + q[:, 2] > 0).all()
    assert (q[:, 3] >= 46 * q[:, 1]).all() and (q[:, 4] >= 46 * q[:, 2]).all() and (q[q[:, 2] == 0, 4] == 0).all()
    assert (np.abs(q[:, 0] / p[:, 0] - 1) <= .05 + 1e-9).all()
    assert 1 - q[:, 1:3].sum() / p[:, 1:3].sum() == pytest.approx(.05, abs=.005)


def test_folds_keep_families_together():
    family = np.array(["Normal"] * 30 + ["A"] * 9 + ["B"] * 6 + ["C"] * 3 + ["D"])
    fold = data_folds(family)
    assert all(len(set(fold[family == f])) == 1 for f in "ABCD") and set(fold[:30]) == {0, 1, 2}


@pytest.mark.parametrize("name", ["cic", "unsw"])
def test_policy_flows_are_fresh(name):
    parts, rows = data.partitions(name, 11), policy_rows(name, 11, 5000)
    group = pd.read_parquet(data.POOL / f"{name}.parquet", columns=["group"]).group.to_numpy()
    assert not np.isin(rows, parts["validation"]).any()
    assert not np.isin(group[rows], group[np.r_[parts["train"], parts["test"]]]).any()


def test_gap_lock_and_provenance():
    for path, digest in json.loads((G / "lock.json").read_text())["outputs"].items():
        assert file_sha256(data.ROOT / path) == digest, path
    record = json.loads((G / "provenance.json").read_text())
    assert record["checks"]["scores_recomputed"] == record["checks"]["scores_total"] > 0
    for path, digest in record["results"].items():
        assert file_sha256(data.OUT / path) == digest, path


def test_status_table_has_every_gap():
    t = pd.read_csv(data.OUT / "summary/gaps.csv")
    assert list(t.id) == [f"G{i}" for i in range(1, 12)] and t.notna().all().all()
    assert set(t.status) <= {"Filled", "Partly filled", "Not filled"}

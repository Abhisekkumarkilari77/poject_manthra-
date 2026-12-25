import json

import numpy as np
import pandas as pd
import pytest

from src.xids.data import PRIMITIVES
from src.xids.external import score


def table(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame(rng.integers(1, 40, (n, 6)).astype(float), columns=PRIMITIVES)
    d["is_udp"] = rng.integers(0, 2, n)
    return d.assign(group=pd.util.hash_pandas_object(d[PRIMITIVES], index=False))


def test_split_keeps_groups_apart_and_drops_near_copies():
    d = table()
    twin = d.assign(duration_s=d.duration_s + 1000)
    twin["group"] = pd.util.hash_pandas_object(twin[PRIMITIVES], index=False)
    d = pd.concat([d, twin], ignore_index=True)
    pool, test, audit = score.split(d)
    assert not set(d.group.iloc[pool]) & set(d.group.iloc[test])
    near = lambda r: set(map(tuple, d.iloc[r][PRIMITIVES[1:]].to_numpy()))
    assert not near(pool) & near(test) and audit["near_copies_removed"] > 0


def test_sample_is_fixed_per_seed_and_comes_from_the_pool():
    pool = np.arange(10, 2000)
    a, b = score.sample(pool, 11), score.sample(pool, 11)
    assert (a == b).all() and len(set(a)) == 500 and set(a) <= set(pool) and (a != score.sample(pool, 22)).any()


def test_labels_read_only_the_asked_rows_and_benign_is_normal():
    raw = pd.DataFrame(dict(Label=["Benign", "Malicious", "Benign"], **{"Attack Type": ["Benign", "SYNFlood", "Benign"]}))
    y, kind = score.decode(raw, np.array([2, 1]))
    assert y.tolist() == [0, 1] and kind.tolist() == ["Benign", "SYNFlood"]
    with pytest.raises(ValueError):
        score.decode(raw.assign(Label=["Benign", None, "Benign"]), np.array([1]))


def test_lock_refuses_a_changed_file(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("one")
    lock = tmp_path / "lock.json"
    score.write_lock(lock, [f])
    score.check_lock(lock)
    f.write_text("two")
    with pytest.raises(score.Refused):
        score.check_lock(lock)
    with pytest.raises(FileExistsError):
        score.write_lock(lock, [f])


def test_gates():
    run = dict(recall=.9, fpr=.04, zero_recall=.5, valid=True)
    assert score.gate_g1([run] * 12) == "CONFIRMED"
    assert score.gate_g1([run] * 11 + [run | dict(fpr=.06)]) == "NOT_CONFIRMED"
    assert score.gate_g1([run] * 11 + [run | dict(valid=False)]) == "INVALID"
    assert score.gate_g2(9, 12, -.001) == "CONFIRMED" and score.gate_g2(8, 12, -.001) == "NOT_CONFIRMED"
    assert score.gate_g2(12, 12, .0) == "NOT_CONFIRMED"
    r = dict(recall=.9, fpr=.04, macro_f1=.8, control_macro_f1=.7)
    assert score.gate_g8([r] * 12) == "CONFIRMED" and score.gate_g8([r] * 11 + [r | dict(macro_f1=.7)]) == "NOT_CONFIRMED"


def test_group_bootstrap_interval_covers_a_clear_difference():
    rng = np.random.default_rng(0)
    wrong = (rng.random(2000) < .2).astype(int)
    good, bad = wrong + rng.random(2000) * .1, rng.random(2000)
    low, high = score.aurc_interval([(good, bad, wrong)] * 2, np.arange(2000) // 4, 200)
    assert low < high < 0


def test_a_gap_needs_every_test_set():
    assert score.both(["CONFIRMED", "CONFIRMED"]) == "CONFIRMED"
    assert score.both(["CONFIRMED", "NOT_CONFIRMED"]) == "NOT_CONFIRMED"
    assert score.both(["CONFIRMED", "INVALID"]) == "INVALID"

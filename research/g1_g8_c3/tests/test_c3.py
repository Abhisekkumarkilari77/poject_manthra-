import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import campaign3 as c  # noqa: E402
import core3 as core  # noqa: E402

spec = importlib.util.spec_from_file_location("c3_data", core.HERE / "data.py")  # campaign c2 has a data.py too
D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)

NAMES = json.loads((core.OUT / "agreement.json").read_text())["kept"]


def test_plan_and_checks_hold():
    c.check_plan()


def test_udp_size_uses_eight_header_bytes():
    d = pd.DataFrame({**{v: [10.0, 10.0] for v in D.CIC_COLUMNS}, "fwd_packets": [2, 2], "bwd_packets": [2, 2], "fh": [64, 64], "bh": [64, 64], "protocol": [17, 6]})
    assert D.cic_added(d).fwd_size_max.tolist() == [38.0, 62.0]


def test_undefined_values_are_zero():
    d = pd.DataFrame({**{v: [5000.0] for v in D.CIC_COLUMNS}, "fwd_packets": [1], "bwd_packets": [0], "fh": [20], "bh": [0], "protocol": [6]})
    a = D.cic_added(d).iloc[0]
    assert a.bwd_size_max == 0 and a.fwd_gap_mean == 0 and a.fwd_size_std == 0 and a.fwd_size_max > 0


def test_link_is_one_to_one_and_prefers_equal_counts():
    base = dict(src_ip="a", dst_ip="b", src_port=1, dst_port=2, protocol=6, start=10.0)
    raw = pd.DataFrame([dict(base, fwd_packets=5, bwd_packets=5), dict(base, fwd_packets=2, bwd_packets=1), dict(base, start=99.0, fwd_packets=2, bwd_packets=1)])
    table = pd.DataFrame([dict(base, fwd_packets=2, bwd_packets=1), dict(base, src_ip="b", dst_ip="a", src_port=2, dst_port=1, fwd_packets=5, bwd_packets=5)])
    assert sorted(map(tuple, D.link(raw, table).tolist())) == [(0, 1, 1), (1, 0, 0)]


@pytest.mark.parametrize("name", core.NETWORKS)
def test_added_inputs_belong_to_the_same_flow(name):
    x = np.asarray(core.table(name)["x"][::7])
    at = {n: np.expm1(x[:, 13 + i].astype(float)) for i, n in enumerate(NAMES)}
    for side, mean, packets in (("fwd", 5, 1), ("bwd", 6, 2)):
        n, size = np.expm1(x[:, packets]).round(), x[:, mean] * 1500
        ok = (at[f"{side}_size_min"] <= size + 26) & (size <= at[f"{side}_size_max"] + 26)  # 26: Ethernet padding of small packets
        assert ok[n > 0].mean() > 0.97 and (at[f"{side}_size_max"][n == 0] == 0).all()


@pytest.mark.parametrize("name", ["cic", "unsw"])
def test_no_sealed_flow(name):
    from xids import final
    assert not final.is_holdout(name)[np.asarray(core.table(name)["row"])].any()
    assert (np.diff(core.table(name)["start"]) >= 0).all()


def test_target_never_trains_and_samples_are_disjoint(monkeypatch):
    used = []
    real = core.table
    monkeypatch.setattr(core, "table", lambda n: used.append(n) or real(n))
    core.sources("cic", 11, core.OLD, False), core.directions("cic", 11)
    assert set(used) == {"unsw", "hikari"}
    a, b = core.source_sample("unsw", 11)
    assert not set(a) & set(b)


def test_consistent_rule():
    d = np.array([[.2, .2, -.2, .04, .1, .3, .2], [.1, -.2, -.1, .3, .2, .2, .06]])
    assert core.consistent(d) == [0, 2, 4, 5, 6]
    assert core.consistent(d[:, :5]) == [0, 1, 2, 3, 4]


def frame(recall, fpr, full, sub):
    return pd.DataFrame([dict(method="R1", arm="labelled", features=f, recall=recall, fpr=fpr, macro_f1=m) for f, m in (("all", full), ("chosen", sub))])


def test_early_stop_needs_both():
    ok = c.early_stop(frame(.8, .05, .7, .72), "R1")
    assert ok["g1_ok"] and ok["g8_ok"]
    assert not c.early_stop(frame(.79, .05, .7, .72), "R1")["g1_ok"] and not c.early_stop(frame(.8, .051, .7, .72), "R1")["g1_ok"]
    assert not c.early_stop(frame(.8, .05, .7, .705), "R1")["g8_ok"]


def test_gates_refuse_after_early_stop(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "OUT", tmp_path)
    (tmp_path / "choice.json").write_text('{"go_on": false}')
    for step in (c.freeze, c.check_frozen):
        with pytest.raises(AssertionError, match="early stop"):
            step()


def test_blocks():
    assert len(c.spans_for("unsw", np.asarray(core.table("unsw")["start"]))) == 20


def small(n=12000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < .2).astype(np.int8)
    x = rng.normal(size=(n, core.width())).astype(np.float32) + 2 * y[:, None]
    start = np.sort(rng.random(n)) * 40000
    return dict(x=x, y=y, start=start, available=start + 1, group=rng.integers(0, 2**60, n).astype(np.uint64))


def test_replay_ignores_future_labels(monkeypatch):
    monkeypatch.setattr(core, "TREES", 10)
    t = small()
    a = c.replay("unsw", t, 11, core.OLD, False)
    late = dict(t, y=np.where(t["start"] > 30000, 1 - t["y"], t["y"]))
    b = c.replay("unsw", late, 11, core.OLD, False)
    early = t["start"][a["ids"]] < 30000
    assert (a["alarm"][early] == b["alarm"][early]).all() and len(a["queried"]) <= 500

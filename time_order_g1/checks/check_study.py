"""python -m pytest time_order_g1/checks/check_study.py"""
import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import study  # noqa: E402

SEED = 11


@pytest.fixture(autouse=True)
def small(monkeypatch):
    for k, v in dict(warmup_flows=4000, block_flows=4000, first_batch=200, batch=60, budget=500).items():
        monkeypatch.setitem(study.SET, k, v)
    monkeypatch.setattr(study.core, "TREES", 20)


def stream(n=24_000, seed=0):
    """Two days of made-up flows. Attacks have a high first input; type b starts late."""
    r = np.random.default_rng(seed)
    start = np.sort(r.integers(0, 2 * 1440, n)) * 60.0
    y = (r.random(n) < 0.15).astype(int)
    family = np.where(y == 1, np.where((start > 1.5 * 86400) & (r.random(n) < 0.7), "b", "a"), "Normal")
    x = r.normal(0, 1, (n, 25)).astype(np.float32)
    x[:, 0] += 5 * y
    return dict(x=x, start=start, ready=start + r.integers(1, 40, n) * 60, copy=r.integers(0, 10**6, n), sender=r.integers(0, 50, n),
                receiver=r.integers(0, 50, n), group=r.integers(0, 10**6, n).astype(np.uint64), y=y, family=family)


def source(seed=5, n=400):
    r = np.random.default_rng(seed)
    y = np.arange(n) % 2
    x = r.normal(0, 1, (n, 25)).astype(np.float32)
    x[:, 0] += 5 * y
    return (x, y), (r.normal(0, 1, (200, 25)).astype(np.float32), np.zeros(200, int))


def played(t, novelty=False, share=1, src=None):
    src = src or source()
    lane = study.lane_of(t["group"], SEED)
    requests, parts = study.schedule(t, lane, SEED)
    requests = [(w, r[:len(r) // share]) for w, r in requests]
    zero = study.core.fit_zero(*src, list(range(25)), novelty, SEED)
    return lane, requests, study.replay(t, lane, requests, parts, src[0], zero, list(range(25)), novelty, SEED)


def same(p, q):
    """The same alarms. Two threads add the tree votes in varying order, so the threshold may differ by rounding."""
    return (p["alarm"] == q["alarm"]).all() and abs(p["threshold"] - q["threshold"]) < 1e-12


def test_labels_are_used_only_after_they_arrive_and_are_never_scored():
    t = stream()
    lane, requests, out = played(t)
    asked_at = {int(i): when for when, rows in requests for i in rows}
    assert len(asked_at) == sum(len(r) for _, r in requests) <= study.SET["budget"]
    assert all(lane[i] and t["ready"][i] <= when for i, when in asked_at.items())
    for p in out:
        assert all(asked_at[int(i)] + 3600 <= p["begins"] <= t["start"][p["rows"]].min() for i in p["have"])
        assert not lane[p["rows"]].any() and not set(p["have"]) & set(p["rows"])
    rows = np.concatenate([p["rows"] for p in out])
    begin = study.engine.blocks(t["start"], 4000, 4000)[0][0]
    assert (rows == begin + np.flatnonzero(~lane[begin:])).all()  # every other flow is scored once, in order
    assert len(out[0]["have"]) == 200 and out[0]["refitted"]


def test_later_flows_change_nothing():
    t = stream()
    _, requests, out = played(t)
    cut = out[2]["rows"][-1] + 1  # everything after the third part is replaced
    changed = {k: v.copy() for k, v in t.items()}
    r = np.random.default_rng(1)
    changed["x"][cut:] = r.normal(3, 9, changed["x"][cut:].shape)
    changed["y"][cut:] = 1 - changed["y"][cut:]
    _, again_requests, again = played(changed)
    for a, b in zip(out[:3], again[:3]):
        assert (a["rows"] == b["rows"]).all() and same(a, b)
    assert (np.concatenate([p["alarm"] for p in out[3:]]) != np.concatenate([p["alarm"] for p in again[3:]])).any()


def test_requests_do_not_see_labels():
    assert not {"y", "labels", "family"} & set(inspect.signature(study.schedule).parameters)
    t = stream()
    lane = study.lane_of(t["group"], SEED)
    a, _ = study.schedule(t, lane, SEED)
    b, _ = study.schedule({k: v for k, v in t.items() if k in ("start", "ready")}, lane, SEED)
    assert all((x[1] == y[1]).all() for x, y in zip(a, b))


def test_broker_refuses_unfinished_scored_repeated_and_too_many():
    b = study.engine.Broker(np.zeros(9, int), np.r_[np.ones(8, bool), False], np.arange(9.0), 3, 3600)
    for rows, now in (([5], 4), ([8], 99), ([1, 1], 99), ([1, 2, 3, 4], 99)):
        with pytest.raises(PermissionError):
            b.request(rows, now)
    b.request([1, 2], 10)
    assert len(b.released(3609)[0]) == 0 and len(b.released(3610)[0]) == 2


@pytest.mark.parametrize("novelty", [False, True])
def test_a_run_repeats_and_finds_an_easy_attack(novelty):
    t = stream()
    a, b = (played(t, novelty)[2] for _ in range(2))
    assert all(same(p, q) for p, q in zip(a, b))
    recall, false_alarms, _ = study.rates(study.measure(t, a)[0]["counts"])
    assert recall > 0.85 and false_alarms < 0.05


def test_a_quarter_of_the_labels_is_part_of_the_full_set():
    t = stream()
    full, part = played(t)[2], played(t, share=4)[2]
    assert len(part[-1]["have"]) <= len(full[-1]["have"]) / 4 and set(part[-1]["have"]) <= set(full[-1]["have"])


def test_threshold_needs_104_normal_labels():
    (x, y), _ = source(n=400)
    none = x[:0], y[:0]
    pick = lambda n: np.r_[np.flatnonzero(y == 0)[:n], np.flatnonzero(y == 1)[:20]]
    assert study.fit(x[pick(103)], y[pick(103)], (x, y), list(range(25)), False, 1) is None
    assert study.fit(x[pick(104)], y[pick(104)], (x, y), list(range(25)), False, 1) is not None
    assert study.engine.cautious_cut(np.arange(103.0), 0.005) is None and study.engine.cautious_cut(np.arange(104.0), 0.005) is not None
    normal = np.flatnonzero(y == 0)[:150]
    assert study.fit(x[normal], y[normal], none, list(range(25)), False, 1) is None  # no attack anywhere: no detector


def test_the_tested_network_is_never_a_source(tmp_path):
    for i, n in enumerate(study.NETWORKS):
        np.savez(tmp_path / f"source_{n}_11.npz", x=np.full((4, 25), i, np.float32), y=np.array([0, 0, 1, 1]), check=np.full((2, 25), i, np.float32))
    for i, n in enumerate(study.NETWORKS):
        (x, y), (check, zeros) = study.sources(n, 11, tmp_path)
        assert len(study.sources_for(n)) == 4 and set(x[:, 0]) == set(check[:, 0]) == set(range(5)) - {i} and not zeros.any() and len(y) == 16


def test_source_rows_are_balanced_and_apart():
    y = (np.random.default_rng(0).random(20_000) < 0.3).astype(int)
    rows, check = study.source_rows(y, "cic", 11)
    assert y[rows].sum() == 1000 and len(rows) == 2000 and len(check) == 1000 and not y[check].any() and not set(rows) & set(check)


@pytest.mark.parametrize("name", study.SET["tested"])
def test_real_tables_hold_no_sealed_flow_and_run_in_time(name):
    from src.xids import final
    t = study.raw(name)
    assert not final.is_holdout(name)[t["row"]].any()
    _, s = study.in_time(name, t)
    assert (np.diff(s["start"]) >= 0).all() and (s["ready"] > s["start"]).all() and s["x"].shape[1] == 25


def test_measure_counts_types_attackers_and_copies():
    t = dict(y=np.array([1, 0, 1, 1, 0, 1]), family=np.array(["a", "Normal", "a", "b", "Normal", "b"]), sender=np.array([1, 2, 1, 1, 2, 3]),
             copy=np.array([7, 8, 7, 9, 5, 6]), start=np.arange(6) * 60.0)
    out = [dict(rows=np.array([2, 3, 4, 5]), alarm=np.array([True, False, True, True]), have=np.array([0, 1]), begins=0.0, refitted=True, threshold=0.5)]
    m, clean = study.measure(t, out)
    assert m["counts"] == (2, 1, 0, 1) and m["without_copies"] == (1, 1, 0, 1) and clean.tolist() == [False, True, True, True]
    assert m["types"] == {"a": dict(labelled=[1, 1], not_yet=[0, 0]), "b": dict(labelled=[0, 0], not_yet=[2, 1])}
    assert m["type_labelled"] == [1, 1] and m["type_not_yet"] == [2, 1] and m["new_attackers"] == [1, 1]


GOOD, BASE = (80, 5, 95, 20), (90, 60, 40, 10)


def records(a=GOOD, e=GOOD, clean=GOOD, host=0.5, last=None):
    out = []
    for i, (n, s) in enumerate(study.RUNS):
        mine = last if last and i == 11 else a
        arms = {k: dict(counts=GOOD, without_copies=GOOD) for k in "ABCD"} | dict(E=dict(counts=e), F=dict(counts=BASE))
        arms["A"] = dict(counts=mine, without_copies=clean)
        out.append(dict(network=n, seed=s, arms=arms, F_without_copies_of_A=BASE, host_rule_recall=host))
    return out


def test_pass_mark():
    r = study.verdict(records())  # exactly 0.80 and 0.05 pass
    assert r["passed"] and not r["weak"] and r["runs_passed"]["A"] == 12
    for bad in ((79, 5, 95, 21), (80, 6, 94, 20)):  # one run just outside is enough to fail
        r = study.verdict(records(last=bad))
        assert not r["passed"] and r["weak"] is None and r["runs_passed"]["A"] == 11 and r["meaning"].startswith("works only")
    assert study.verdict(records(a=BASE, e=BASE))["meaning"] == "both fail"
    assert not study.passes(GOOD, GOOD)  # must be better than source only
    with pytest.raises(AssertionError):
        study.verdict(records()[:11])


def test_weak_pass():
    assert study.verdict(records(clean=(79, 5, 95, 21)))["weak"] and study.verdict(records(host=0.8))["weak"]


def test_choice_of_the_version():
    rows = lambda v, far, recall: [dict(network=n, version=v, false_alarms=f, recall=recall) for n, f in zip("abc", far)]
    good, bad = (0.01, 0.02, 0.05), (0.01, 0.02, 0.06)
    assert study.pick(rows("D1", bad, 0.9) + rows("D2", good, 0.1))["version"] == "D2"
    assert study.pick(rows("D1", good, 0.5) + rows("D2", good, 0.504))["version"] == "D1"
    assert study.pick(rows("D1", good, 0.5) + rows("D2", good, 0.506))["version"] == "D2"
    assert study.pick(rows("D1", good, 0.5) + rows("D2", bad, 0.9))["version"] == "D1"

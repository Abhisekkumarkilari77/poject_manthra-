"""python -m pytest label_choice_g1/checks/check_choice.py"""
import inspect
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import choose  # noqa: E402
import run  # noqa: E402


def made_up(seed=0, n=20_000):
    r = np.random.default_rng(seed)
    return dict(sender=r.integers(0, 40, n), minute=r.integers(5000, 6500, n).astype(np.int32), group=r.integers(0, 90_000, n).astype(np.uint64))


def test_halves_share_no_block_no_copy_and_keep_the_gap():
    t = made_up()
    for seed in (11, 22):
        a, b = choose.halves(**t, seed=seed)
        assert len(a) > 5000 and len(b) > 500 and not set(t["group"][a]) & set(t["group"][b])
        start = t["minute"].min() - 10
        for s in range(40):
            mine = np.unique((t["minute"][a][t["sender"][a] == s] - start) // 10) * 10 + start
            other = t["minute"][b][t["sender"][b] == s]
            assert not ((other[:, None] >= mine - 5) & (other[:, None] < mine + 15)).any()


def test_half_of_the_blocks():
    t = made_up()
    m, block = choose.blocks(t["sender"], t["minute"])
    here = block(m)
    a, _ = choose.halves(**t, seed=11)
    assert len(np.unique(here[a])) == len(np.unique(here)) // 2


def test_choices_repeat_stay_in_the_half_and_keep_the_budget():
    t, x = made_up(), np.random.default_rng(1).random((20_000, 5))
    a, _ = choose.halves(**t, seed=11)
    for pick in (lambda: choose.random_choice(a, 2000, 11), lambda: choose.spread_choice(a, x, t["sender"], t["minute"], 2000, 400, 11)):
        got = pick()
        assert len(got) == len(set(got)) == 2000 and np.isin(got, a).all() and (got == pick()).all()


def test_no_label_can_reach_the_choice():
    for f in (choose.halves, choose.random_choice, choose.spread_choice, choose.deal):
        assert not {"y", "label", "labels", "family"} & set(inspect.signature(f).parameters)
    for f in (run.table, run.choices):  # they never open a label file
        assert "LABELS" not in inspect.getsource(f) and "labels(" not in inspect.getsource(f)


def test_deal_takes_turns_over_groups_hosts_and_blocks():
    # group 0: host 1 (block 10: 90 flows, block 11: 5 flows), host 2 (block 20: 5 flows). group 1: host 3, 3 flows
    groups = np.r_[np.zeros(100, int), np.ones(3, int)]
    sender = np.r_[np.full(95, 1), np.full(5, 2), np.full(3, 3)]
    block = np.r_[np.full(90, 10), np.full(5, 11), np.full(5, 20), np.full(3, 30)]
    for seed in range(20):
        got = choose.deal(groups, sender, block, 11, np.random.default_rng(seed))
        assert len(set(got)) == 11 and (groups[got] == 1).sum() == 3  # a small group gives all it has
        big = got[groups[got] == 0]
        assert (sender[big] == 1).sum() == (sender[big] == 2).sum() == 4 and (block[big] == 10).sum() == (block[big] == 11).sum() == 2


def test_spread_finds_a_rare_pattern_that_random_mostly_misses():
    r = np.random.default_rng(3)
    x = np.r_[r.normal(0, 1, (50_000, 4)), r.normal(9, 0.1, (10, 4))]
    sender, minute = r.integers(0, 30, len(x)), r.integers(0, 600, len(x))
    pool = np.arange(len(x))
    found = [(choose.spread_choice(pool, x, sender, minute, 2000, 400, s) >= 50_000).sum() for s in range(5)]
    luck = [(choose.random_choice(pool, 2000, s) >= 50_000).sum() for s in range(5)]
    assert min(found) >= 3 and np.mean(luck) < 2


def test_a_run_without_attack_labels_counts_as_zero():
    t = made_up() | dict(receiver=np.zeros(20_000, int), x={v: np.random.default_rng(2).random((20_000, 3)) for v in run.VIEWS})
    y = np.zeros(20_000, int)
    y[:50] = 1
    a = np.arange(100, 2100)
    rows = run.score("nidd", t, y, np.where(y == 1, "x", "-"), 11, dict(scored=np.r_[np.arange(100), np.arange(3000, 6000)], random=a, spread=a))
    assert len(rows) == 12 and all(q["recall"] == 0 and q["label_attacks"] == 0 for q in rows)


def rows(net, spread, name_tag=0.1, new=0.9):
    """spread: recall per (view, model)."""
    return [dict(network=net, seed=s, way=w, view=v, model=m, recall=spread.get((v, m), 0.5) if w == "spread" else 0.4, name_tag=name_tag, recall_new_attackers=new)
            for s in (1, 2) for w in run.WAYS for v in run.VIEWS for m in ("forest", "lightgbm")]


SET = dict(networks=["a", "b"], deciding_views=["plain", "relative"], needed_on_every_network=0.8, name_tag_margin=0.01, new_attackers_needed=0.8)
GOOD = {("plain", "forest"): 0.9}


def test_pass_mark():
    r = run.verdict(rows("a", GOOD) + rows("b", GOOD), SET)
    assert r["passed"] and not r["weak"] and r["networks"]["a"]["seeds_better"] == 2 and abs(r["networks"]["a"]["gain"] - 0.5) < 1e-9
    r = run.verdict(rows("a", GOOD) + rows("b", {("plain", "forest"): 0.7999}), SET)
    assert not r["passed"] and r["too_low"] == ["b"] and r["weak"] is None
    assert not run.verdict(rows("a", GOOD) + rows("b", {("old", "forest"): 0.95}), SET)["passed"]  # old inputs do not decide


def test_weak_pass():
    assert run.verdict(rows("a", GOOD) + rows("b", {("relative", "lightgbm"): 0.9}), SET)["weak"]  # no single detector for both
    assert run.verdict(rows("a", GOOD) + rows("b", GOOD, name_tag=0.895), SET)["weak"]
    assert run.verdict(rows("a", GOOD) + rows("b", GOOD, new=0.7), SET)["weak"]

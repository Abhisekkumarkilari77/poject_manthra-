"""python -m pytest checks/check_reach.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import reach  # noqa: E402

SET = dict(networks=["a", "b"], name_tag_margin=0.01, needed_on_every_network=0.8)


def made_up(seed=0, n=20000):
    r = np.random.default_rng(seed)
    return dict(sender=r.integers(0, 40, n), receiver=r.integers(0, 40, n), minute=r.integers(5000, 6500, n), group=r.integers(0, 9000, n).astype(np.uint64),
                y=r.integers(0, 2, n))


def test_labelled_and_scored_flows_are_apart():
    t = made_up()
    for seed in (11, 22):
        a, b = reach.split(t, seed, 1000, 4000)
        assert len(a) == 1000 and len(b) > 500 and not set(t["group"][a]) & set(t["group"][b])
        start = t["minute"].min() - 10
        for s in range(40):
            mine = np.unique((t["minute"][a][t["sender"][a] == s] - start) // 10) * 10 + start  # first minute of each labelled block
            other = t["minute"][b][t["sender"][b] == s]
            assert not ((other[:, None] >= mine - 5) & (other[:, None] < mine + 15)).any()


def test_split_repeats():
    t = made_up()
    assert all((u == v).all() for u, v in zip(reach.split(t, 11, 1000, 4000), reach.split(t, 11, 1000, 4000)))


def test_best_recall_matches_a_slow_search():
    rng = np.random.default_rng(1)
    for _ in range(50):
        y, s = rng.integers(0, 2, 200), rng.integers(0, 30, 200) / 30
        slow = max([(s[y == 1] >= c).mean() for c in np.unique(s) if (s[y == 0] >= c).mean() <= 0.05], default=0)
        assert reach.best_recall(y, s)[0] == slow


def test_name_tag_remembers_hosts():
    t = dict(sender=np.array([1, 1, 2, 2, 1, 2, 3]), receiver=np.array([9, 9, 8, 8, 7, 7, 7]), y=np.array([1, 1, 0, 0, 1, 0, 0]))
    assert reach.name_tag(t, np.arange(4), np.array([4, 5, 6])).tolist() == [1.0, 0.5, 0.5]


def test_stop_rule_and_weak_mark():
    def rows(net, plain, tag, new):
        return [dict(network=net, view=v, model=m, recall=plain if v != "old" else 0.5, name_tag=tag, recall_new_attackers=new)
                for v in reach.VIEWS for m in ("forest", "lightgbm")]
    r = reach.verdict(rows("a", 0.95, 0.5, 0.9) + rows("b", 0.79, 0.5, 0.9), SET)
    assert r["too_low"] == ["b"] and not r["go_on"] and not r["networks"]["a"]["weak"]
    r = reach.verdict(rows("a", 0.95, 0.945, 0.9) + rows("b", 0.80, 0.5, 0.7), SET)
    assert r["go_on"] and r["networks"]["a"]["weak"] and r["networks"]["b"]["weak"]

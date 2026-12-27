import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/g5_g6_v2"))
import g5g6 as s  # noqa: E402


def test_cut_off_keeps_the_limit():
    score = np.random.default_rng(0).random(500).round(1)
    wrong = np.random.default_rng(1).random(500) < .1
    assert (score >= s.lowest_cut(score, wrong, .15))[~wrong].mean() <= .15


def test_budget_and_ties():
    class Same:
        def predict_proba(self, x):
            return np.full((len(x), 2), .5)
    t = pd.DataFrame(dict(entropy=[.1, .5, .3, .5, .2], distance=0, predicted_class=0))
    assert s.pick(Same(), t, .4).tolist() == [1, 3]


def test_signals_do_not_use_labels():
    assert not {"wrong", "attack", "label", "y"} & set(s.WITH + s.WITHOUT + s.RISK) and not set(s.SHAP) & set(s.RISK)


def test_parts_are_separate():
    r, c = s.target_parts("unsw", 11)
    assert [len(r[k]) for k in ("adapt", "checker", "evaluation")] == [500, 500, 20000]

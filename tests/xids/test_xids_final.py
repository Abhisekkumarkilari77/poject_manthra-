"""Checks for the final G5, G9 and G11 study."""
import numpy as np
import pytest

from src.utils.label_vault import assert_disjoint
from src.xids import data
from src.xids.features import valid_change
from src.xids.final import CFG, MASK, dev_labels, groups, is_holdout, rows
from src.xids.models import JointNet
from src.xids.robust import TunedNet

NET = {**CFG["network"], "epochs": 2}


@pytest.fixture(scope="module")
def sample():
    r = rows("unsw", 11)["train"][:6000]
    return data.flows("unsw")[r], dev_labels("unsw")[r], data.folds("unsw", r)


@pytest.mark.parametrize("name", ["cic", "unsw"])
def test_holdout_is_disjoint_and_masked(name):
    y, held = dev_labels(name), is_holdout(name)
    assert (y[held] == MASK).all() and np.isin(y[~held], (0, 1)).all()
    for seed in CFG["seeds"]["approved"] + CFG["seeds"]["confirmation"]:
        r = rows(name, seed)
        assert_disjoint({k: np.unique(groups(name)[v]) for k, v in r.items()})
        assert held[r["final"]].all() and not held[np.r_[r["train"], r["validation"], r["dev"]]].any()


@pytest.mark.parametrize("old, new", [((0, 0, 0), (1, 0, 0, 0)), ((1, 1, 0.2), (1, 1, 1, 0.2))])
def test_defaults_reproduce_the_existing_network(sample, old, new):
    from src.xids.features import features
    p, y, e = sample
    a, b = JointNet(NET, old, 3).fit(p, y, e), TunedNet(NET, new, 3).fit(p, y, e)
    assert np.allclose(a.margin(features(p)), b.margin(features(p)), atol=1e-6)


def test_adversarial_copies_are_valid_and_harder(sample):
    from src.xids.features import features
    p, y, e = sample
    m = TunedNet(NET, (1, 0, 1, 0), 3, search=8, attack_only=True).fit(p, y, e)
    q = m._adversarial(p, y, 1, np.random.default_rng(0))
    assert valid_change(p, q, 5.0).all() and (q[y == 0] == p[y == 0]).all()
    assert m.margin(features(q))[y == 1].mean() < m.margin(features(p))[y == 1].mean()


@pytest.mark.parametrize("mode", ["uncertainty", "gradnorm"])
def test_weighting_modes_train_and_log(sample, mode):
    p, y, e = sample
    m = TunedNet(NET, (1, 1, 1, 0.2), 3, mode=mode, diagnose=True).fit(p, y, e)
    assert len(m.history) == 2 and all(np.isfinite(list(h.values())).all() for h in m.history)
    assert -1 <= m.history[0]["cos_robustness"] <= 1


def test_masked_labels_cannot_be_trained_on(sample):
    p, y, e = sample
    with pytest.raises(ValueError):
        TunedNet(NET, (1, 0, 0, 0), 3).fit(p, np.full(len(p), MASK), e)

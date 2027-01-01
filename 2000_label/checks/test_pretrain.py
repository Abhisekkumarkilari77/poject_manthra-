import numpy as np
import pytest


def related(n=3000, width=25, seed=0):
    """Columns that can be rebuilt from each other."""
    rng = np.random.default_rng(seed)
    return (rng.normal(size=(n, 4)) @ rng.normal(size=(4, width)) + 0.05 * rng.normal(size=(n, width))).astype(np.float32)


def test_scaler_clips():
    import model
    x = related()
    z = model.Scaler().fit(x)(x * 100)
    assert z.dtype == np.float32 and z.max() <= 3 and z.min() >= -3


def test_rebuild_beats_column_mean():
    import model
    x = related()
    encoder, scaler = model.pretrain(x, 11)
    z = scaler(x)
    assert encoder.loss < 0.5 * float(((z - z.mean(0)) ** 2).mean())


def test_same_seed_same_weights():
    import model
    x = related(1000)
    a, b, c = (model.pretrain(x, s, epochs=2)[0].state_dict() for s in (11, 11, 22))
    assert all((a[k] == b[k]).all() for k in a) and any((a[k] != c[k]).any() for k in a)


def test_continuing_keeps_the_scaler_and_the_start():
    import model
    x = related(1000)
    encoder, scaler = model.pretrain(x, 11, epochs=2)
    before = {k: v.clone() for k, v in encoder.state_dict().items()}
    further, same = model.pretrain(related(500, seed=1), 11, start=(encoder, scaler), epochs=1)
    assert same is scaler and all((encoder.state_dict()[k] == before[k]).all() for k in before)
    assert any((further.state_dict()[k] != before[k]).any() for k in before)


def test_scored_row_refused():
    import model
    import tables
    n = 100
    net = tables.Net("cic", np.ones((n, 6)), np.zeros((n, 12)), np.zeros(n, int), np.full(n, "-"), np.arange(n), np.zeros(n),
                     np.arange(n), np.arange(n))
    parts = dict(warmup=np.arange(10))
    assert model.warmup_inputs(net, parts, np.arange(10)).shape == (10, 25)
    with pytest.raises(ValueError):
        model.warmup_inputs(net, parts, np.array([9, 10]))

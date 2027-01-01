import numpy as np
import pytest


def rows(x, y, w=None, start=0):
    import train
    n = len(y)
    return train.Rows(x=x, p=np.zeros((n, 6)), counts=None, y=np.asarray(y), w=np.ones(n) if w is None else w,
                      id=np.arange(start, start + n))


def separable(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    x = rng.normal(size=(n, 25)).astype(np.float32)
    x[y == 1, :3] += 5
    return x, y


def fits(seed=11):
    import model
    import train
    x, _ = separable(seed=9)
    scaler = model.Scaler().fit(x)
    encoder = model.new_layer(lambda: model.Encoder(25), seed)
    return dict(forest=lambda r: train.fit_forest(r.x, r.y, r.w, seed),
                network=lambda r: train.fine_tune(encoder, scaler, r.x, r.y, r.w, seed))


def test_weights():
    import train
    assert train.weights(2000, 200) == (1.0, 50.0)
    assert train.weights(0, 200) == (1.0, 1.0) and train.weights(2000, 0) == (1.0, 1.0)


def test_labels_weigh_five_times_the_source():
    import train
    xs, ys = separable(1000, 1)
    xl, yl = separable(100, 2)
    got = train.training_rows(rows(xl, yl), rows(xs, ys, start=5000))
    assert len(got) == 1100 and got.w[:1000].sum() == 1000 and got.w[1000:].sum() == pytest.approx(5000)


def test_too_few_normals():
    import train
    s = np.linspace(0, 1, 104)
    assert train.threshold_from(s[:103], np.zeros(103, int)) is None
    assert train.threshold_from(s, np.zeros(104, int)) is not None
    assert train.threshold_from(np.r_[s[:103], np.nan], np.zeros(104, int)) is None


def test_threshold_is_above_a_score_it_must_exclude():
    import train
    s = np.full(500, 0.999999, np.float64)
    cut = train.threshold_from(s, np.zeros(500, int))
    assert not train.Fitted(None, cut).alarm(s).any()
    assert not train.Fitted(None, None).alarm(s).any()


@pytest.mark.parametrize("kind", ["forest", "network"])
def test_separable(kind):
    import train
    x, y = separable()
    xt, yt = separable(5000, 5)
    fit = fits()[kind]
    cut = train.set_threshold(fit, rows(x, y), None, np.arange(len(y)))
    alarm = train.Fitted(fit(rows(x, y)), cut).alarm(fit(rows(x, y)).probability(xt))
    assert alarm[yt == 1].mean() >= 0.99 and alarm[yt == 0].mean() <= 0.05


def test_made_up_labels():
    import train
    rng = np.random.default_rng(3)
    x, xt = rng.normal(size=(2000, 25)).astype(np.float32), rng.normal(size=(20000, 25)).astype(np.float32)
    y, yt = (rng.random(2000) < 0.3).astype(int), (rng.random(20000) < 0.3).astype(int)
    fit = fits()["forest"]
    cut = train.set_threshold(fit, rows(x, y), None, np.arange(len(y)))
    alarm = train.Fitted(None, cut).alarm(fit(rows(x, y)).probability(xt))
    assert abs(alarm[yt == 1].mean() - alarm[yt == 0].mean()) <= 0.03


@pytest.mark.parametrize("kind", ["forest", "network"])
def test_one_class(kind):
    import train
    x, _ = separable(800)
    labels = rows(x, np.zeros(800, int))
    fit = fits()[kind]
    assert train.set_threshold(fit, labels, None, np.arange(800)) is None
    assert len(fit(labels).probability(x)) == 800


def test_no_labels_uses_the_source_check_normals():
    import train
    x, y = separable()
    check, _ = separable(1000, 7)
    cut = train.set_threshold(fits()["forest"], rows(x[:0], y[:0]), rows(x, y), np.empty(0), check_x=check)
    assert cut is not None


def test_no_later_labels():
    import train
    x, y = separable(800)
    changed = y.copy()
    changed[650:] = 1 - changed[650:]  # only the last slice
    fit = fits()["forest"]
    a, _ = train.held_out(fit, rows(x, y), None, np.arange(800))
    b, _ = train.held_out(fit, rows(x, changed), None, np.arange(800))
    assert np.isnan(a[:200]).all() and np.array_equal(a[200:600], b[200:600])


def test_slices_follow_time_not_row_order():
    import train
    x, y = separable(800)
    time = np.arange(800)[::-1]
    a, _ = train.held_out(fits()["forest"], rows(x, y), None, time)
    assert np.isnan(a[600:]).all() and not np.isnan(a[:600]).any()


def test_folds_score_every_label():
    import train
    x, y = separable(800)
    a, _ = train.held_out(fits()["forest"], rows(x, y), None, None)
    assert not np.isnan(a).any()


class Recorder:
    """Stands in for a fit: remembers the rows and returns probabilities from the first column."""

    def __init__(self):
        self.seen = []

    def __call__(self, r):
        import train
        self.seen.append(r)
        return train.Model(lambda x: x[:, 0].astype(np.float64), lambda x: x[:, 0])


def test_pseudo_weight():
    import train
    real = rows(np.zeros((100, 1)), np.r_[np.zeros(50, int), np.ones(50, int)], w=np.full(100, 2.0))
    unlabelled = rows(np.r_[np.full(7000, 0.999), np.full(6000, 0.001), np.full(10, 0.5)][:, None], np.full(13010, -1), start=1000)
    fit = Recorder()
    got = train.self_train(fit, real, unlabelled)
    assert len(fit.seen) == 3
    last = fit.seen[-1]
    assert len(last) == 10100 and (last.y == 1).sum() == 5050 and (last.y == 0).sum() == 5050
    assert last.w[100:].sum() == pytest.approx(0.3 * 200) and (last.w[:100] == 2).all()
    assert len(got.pseudo_ids) == 10000 and got.pseudo_ids.isdisjoint(range(100))


def test_no_self_training_with_one_class():
    import train
    fit = Recorder()
    train.self_train(fit, rows(np.zeros((100, 1)), np.zeros(100, int)), rows(np.full((50, 1), 0.999), np.full(50, -1), start=500))
    assert len(fit.seen) == 1


def test_augment_and_extra_loss_are_used():
    import model
    import train
    x, y = separable(512)
    scaler = model.Scaler().fit(x)
    encoder = model.new_layer(lambda: model.Encoder(25), 11)
    seen = []

    def augment(epoch, margin):
        seen.append((epoch, margin(x[:3]).shape))
        return x

    def extra_loss(loss, env):
        assert loss.shape == env.shape
        return loss.mean() * 0

    train.fine_tune(encoder, scaler, x, y, np.ones(512), 11, env=np.zeros(512), augment=augment, extra_loss=extra_loss)
    assert [e for e, _ in seen] == list(range(30)) and seen[0][1] == (3,)


def test_base_encoder_is_not_changed_and_frozen_stays():
    import model
    import train
    x, y = separable(512)
    scaler = model.Scaler().fit(x)
    encoder = model.new_layer(lambda: model.Encoder(25), 11)
    before = [v.clone() for v in encoder.state_dict().values()]
    free = train.fine_tune(encoder, scaler, x, y, np.ones(512), 11)
    assert all((a == b).all() for a, b in zip(before, encoder.state_dict().values()))
    frozen = train.fine_tune(encoder, scaler, x, y, np.ones(512), 11, freeze_encoder=True)
    assert all((a == b).all() for a, b in zip(before, frozen.encoder.state_dict().values()))
    assert any((a != b).any() for a, b in zip(before, free.encoder.state_dict().values()))


@pytest.mark.parametrize("kind", ["forest", "network"])
def test_repeatable(kind):
    x, y = separable(600)
    a, b = (fits()[kind](rows(x, y)).probability(x) for _ in range(2))
    assert a.dtype == np.float64 and np.array_equal(a, b)

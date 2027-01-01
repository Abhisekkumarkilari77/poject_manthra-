import numpy as np


def test_counts():
    import measure
    y, alarm = np.array([1, 1, 0, 0, 1]), np.array([True, False, True, False, True])
    assert measure.counts(y, alarm) == [2, 1, 1, 1]


def test_near_copy():
    import measure
    seen = np.array([[10.0, 5, 3, 500, 300, 0]])
    got = measure.near_copy(np.array([[10.01, 5, 3, 500, 300, 0], [10.0, 5, 3, 501, 300, 0], [20.0, 5, 3, 500, 300, 0]]), seen)
    assert got.tolist() == [True, False, False]


def test_host_recall():
    import measure
    import tables
    n = 400
    sender = np.tile([1, 2], n // 2)
    net = tables.Net("cic", np.zeros((n, 6)), np.zeros((n, 12)), (sender == 1).astype(int), np.full(n, "x"), np.arange(n), sender,
                     np.zeros(n), np.arange(n))
    net.receiver = np.zeros(n, int)
    assert measure.host_recall(net, np.arange(100), np.arange(100, n)) == 1.0
    net.sender = None
    assert measure.host_recall(net, np.arange(100), np.arange(100, n)) is None

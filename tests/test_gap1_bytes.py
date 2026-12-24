"""Byte features for the Gap 1 retry. Synthetic data only."""
import numpy as np

from scripts.run_gap1_bytes import best_possible, byte_features
from src.data.ip_bytes import cic_ip_bytes, ton_ip_bytes, unsw_ip_bytes
from src.models.protocol_experts import ProtocolExpertClassifier

GATE = dict(balanced_accuracy=0.65, attack_recall=0.65, fpr=0.20)


def test_same_flow_gives_the_same_features_from_every_dataset():
    protocol, packets = np.array([17]), np.array([[2, 1]])
    cic = np.column_stack([cic_ip_bytes([100], [2], [16], protocol), cic_ip_bytes([200], [1], [8], protocol)])
    unsw = np.column_stack([unsw_ip_bytes([156], protocol), unsw_ip_bytes([228], protocol)])
    ton = np.column_stack([ton_ip_bytes([156], protocol), ton_ip_bytes([228], protocol)])
    a, b, c = (byte_features(packets, v, 46) for v in (cic, unsw, ton))
    assert np.array_equal(a, b) and np.array_equal(b, c)
    np.testing.assert_allclose(a[0], [np.log1p(78), np.log1p(228), np.log1p(384), 156 / 384])


def test_ethernet_padding_does_not_change_small_packets():
    packets = np.array([[3, 2]])
    assert np.array_equal(byte_features(packets, [[120, 80]], 46), byte_features(packets, [[138, 92]], 46))


def test_unknown_bytes_stay_missing_and_no_packets_count_zero():
    x = byte_features([[2, 0], [2, 1], [0, 0]], [[200, np.nan], [np.nan, 100], [0, 0]], 46)
    assert x[0].tolist() == [np.log1p(100), 0.0, np.log1p(200), 1.0]
    assert np.isnan(x[1, [0, 2, 3]]).all() and x[1, 1] == np.log1p(100)
    assert x[2].tolist() == [0.0, 0.0, 0.0, 0.5]


def test_best_possible_threshold_diagnostic():
    y = np.repeat([0, 1], 100)
    good = np.concatenate([np.linspace(0, 0.5, 100), np.linspace(0.4, 1, 100)])
    assert best_possible(y, good, GATE)[1]
    assert best_possible(y, -good, GATE)[1] is False


def test_expert_ignores_a_column_that_is_missing_for_its_whole_protocol():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 2)).astype(np.float32)
    y, protocol = (x[:, 0] > 0).astype(int), np.repeat([0, 2], 300)
    x[protocol == 2, 1] = np.nan
    model = ProtocolExpertClassifier(max_iter=10, random_state=0).fit(x, y, protocol)
    filled = x.copy()
    filled[protocol == 2, 1] = 5.0
    icmp = protocol == 2
    assert np.isnan(x[icmp, 1]).all()  # the caller's data is not changed
    assert np.array_equal(model.predict_proba(x[icmp], protocol[icmp]), model.predict_proba(filled[icmp], protocol[icmp]))

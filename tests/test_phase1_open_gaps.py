"""Byte units, the size-consistency signal and the label vault. Synthetic data only."""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.data.ip_bytes import agreement, cic_ip_bytes, ton_ip_bytes, unsw_ip_bytes
from src.defense.size_consistency import SizeConsistency
from src.utils.label_vault import SealedLabels, assert_disjoint, write_lock
from src.utils.leakage import LeakageError


def test_same_packets_give_the_same_ip_bytes_in_every_dataset():
    # 2 UDP packets with 50 payload bytes each, then 3 TCP packets with 100 payload bytes in total
    protocol, packets = np.array([17, 6]), np.array([2, 3])
    expected = [2 * (20 + 8 + 50), 3 * 40 + 100]
    assert cic_ip_bytes([100, 100], packets, [16, 60], protocol).tolist() == expected
    assert unsw_ip_bytes(expected, protocol).tolist() == expected
    assert ton_ip_bytes(expected, protocol).tolist() == expected


def test_unconvertible_bytes_are_missing_not_guessed():
    assert np.isnan(cic_ip_bytes([10, 10], [2, 2], [-5, 0], [6, 1])).all()
    assert np.isnan(unsw_ip_bytes([100], np.array([0]))).all()


def test_agreement_separates_exact_padded_and_wrong_units():
    packets, truth = np.full(500, 2.0), np.full(500, 80.0)
    call = lambda v: agreement(v, truth, packets, padding=6, share=0.95, minimum=200)["verdict"]
    assert call(truth) == "EXACT"
    assert call(truth + 12) == "BOUNDED"
    assert call(truth + 13) == call(truth - 1) == call(truth * 0.5) == "NOT_VERIFIED"
    assert agreement(truth[:50], truth[:50], packets[:50], 6, 0.95, 200)["verdict"] == "TOO_FEW_FLOWS"
    half_missing = np.where(np.arange(500) % 2, truth, np.nan)
    assert call(half_missing) == "NOT_VERIFIED"


def _traffic(n=2000):
    rng = np.random.default_rng(0)
    packets = np.column_stack([np.full(n, 4), np.zeros(n)])
    size = rng.normal(500, 50, n)
    return np.full(n, 6), packets, np.column_stack([size * 4, np.zeros(n)])


def test_v_is_low_for_typical_and_high_for_unusual_sizes():
    model = SizeConsistency([1, 2, 3, 5, 9], 50, 6).fit(*_traffic())
    packets = np.array([[4, 0]] * 3)
    v = model.score(np.array([6, 6, 6]), packets, np.array([[2000, 0], [2004, 0], [200, 0]]))
    assert v[0] < 0.2 and v[1] < 0.2 and v[2] == 1.0
    unseen = model.score(np.array([47, 6, 6]), packets, np.array([[2000, 0], [np.nan, 0], [2000, 0]]))
    assert unseen[0] == 1.0 and unseen[1] == 0.5


def _vault(tmp_path):
    np.save(tmp_path / "y.npy", np.array([0, 1, 1, 0]))
    (tmp_path / "scores.json").write_text("[0.1, 0.9]")
    return SealedLabels(tmp_path / "y.npy", name="t"), tmp_path / "scores.json", tmp_path / "lock.json"


def test_sealed_labels_stop_a_direct_model_fit(tmp_path):
    sealed, _, lock = _vault(tmp_path)
    for touch in (lambda: np.asarray(sealed), lambda: sealed[0], lambda: list(sealed), lambda: sealed == 1, lambda: len(sealed),
                  lambda: LogisticRegression().fit(np.zeros((4, 1)), sealed), lambda: sealed.open(lock)):
        with pytest.raises(LeakageError):
            touch()


def test_labels_open_only_while_locked_outputs_are_unchanged(tmp_path):
    sealed, scores, lock = _vault(tmp_path)
    write_lock(lock, [sealed], [scores])
    assert sealed.open(lock).tolist() == [0, 1, 1, 0]
    with pytest.raises(FileExistsError):
        write_lock(lock, [sealed], [scores])
    scores.write_text("[0.9, 0.1]")
    with pytest.raises(LeakageError, match="changed after locking"):
        sealed.open(lock)


def test_lock_must_name_the_same_labels(tmp_path):
    sealed, scores, lock = _vault(tmp_path)
    write_lock(lock, [sealed], [scores])
    np.save(tmp_path / "y.npy", np.array([1, 1, 1, 0]))
    with pytest.raises(LeakageError, match="does not cover"):
        sealed.open(lock)


def test_audit_catches_one_planted_row():
    train, target = [f"cic:{i}" for i in range(1000)], [f"ton:{i}" for i in range(1000)]
    assert assert_disjoint(dict(train=train, target=target)) == dict(train=1000, target=1000)
    with pytest.raises(LeakageError, match="1 identifiers appear in both 'train' and 'target'"):
        assert_disjoint(dict(train=train + [target[7]], target=target))

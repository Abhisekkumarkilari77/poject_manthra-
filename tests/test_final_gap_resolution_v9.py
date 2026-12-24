import io
import struct
import zipfile
import itertools
from fractions import Fraction
import numpy as np
import pytest

from scripts.v9_integrity import inspect_local
from scripts.v9_recover import packets
from scripts.v9_development import aurc
from scripts.v9_replay import rank_weights, paired_interval
from src.defense.joint_risk.feasibility_certificate import (
    compute_feasibility_certificate,
)


@pytest.mark.parametrize("wide", [True, False])
def test_partial_archive_only_verifies_complete_payload(tmp_path, wide):
    class Pipe(io.BytesIO):
        def seek(self, *args):
            raise io.UnsupportedOperation

    s = Pipe()
    with zipfile.ZipFile(s, "w", compression=zipfile.ZIP_STORED) as z:
        for i in [1, 2]:
            with z.open(f"{i}.pcap", "w", force_zip64=wide) as handle:
                handle.write(b"examplePK\x07\x08" + bytes(range(70)))
    data = bytearray(s.getvalue())
    # Our ZIP64 reader requires independently declared sizes, as in the damaged archive.
    if wide:
        for at in [0, data.index(b"PK\x03\x04", 1)]:
            struct.pack_into("<QQ", data, at + 30 + len("1.pcap") + 4, 81, 81)
    path = tmp_path / "truncated.zip"
    path.write_bytes(data[: data.index(b"PK\x01\x02") - 27])
    before = path.read_bytes()
    result = inspect_local(path)
    assert [r["verified"] for r in result] == [True, False]
    assert path.read_bytes() == before
    data[result[0]["offset"]] ^= 1
    path.write_bytes(data)
    assert not inspect_local(path)[0]["verified"]


def test_classic_packet_boundary(tmp_path):
    p = tmp_path / "test.pcap"
    header = struct.pack("<IHHIIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1)
    p.write_bytes(header + struct.pack("<IIII", 1, 0, 4, 4) + b"abcd")
    assert packets(p) == 1
    p.write_bytes(p.read_bytes()[:-1])
    with pytest.raises(ValueError):
        packets(p)


def test_discrete_budget_and_denominator():
    c = compute_feasibility_certificate([0] * 10, [1] * 3 + [0] * 7, 0.8, 0.15)
    assert c["max_rejection_budget"] == 2 and c["oracle_feasible"]
    assert not compute_feasibility_certificate([0, 1], [1, 1], 0.5, 0.1)[
        "oracle_feasible"
    ]


@pytest.mark.parametrize("cov,cap", [(0.8, 0.1), (0.95, 0.15), (0.5, 0.5)])
def test_oracle_against_exhaustive_acceptance(cov, cap):
    for tn, fp, tp in itertools.product(range(3), repeat=3):
        y = np.array([0] * (tn + fp) + [1] * (tp + 1))
        pred = np.array([0] * tn + [1] * (fp + tp) + [0])
        valid = False
        for mask in itertools.product([False, True], repeat=len(y)):
            accepted = np.array(mask)
            benign = accepted & (y == 0)
            if (
                sum(mask) >= Fraction(str(cov)) * len(y)
                and benign.any()
                and pred[benign].mean() <= cap
                and not ((~accepted) & (y == 1) & (pred == 1)).any()
            ):
                valid = True
        assert (
            compute_feasibility_certificate(y, pred, cov, cap)["oracle_feasible"]
            == valid
        )


def test_tied_risk_invariant_to_permutation():
    assert aurc(np.array([True, False]), [0.1, 0.1]) == 0.5
    assert aurc(np.array([False, True]), [0.1, 0.1]) == 0.5


def test_lack_of_error_support_is_not_a_pass():
    with pytest.raises(ValueError):
        rank_weights(np.ones((8, 3)), np.zeros(8, dtype=bool), 11)
    lo, hi = paired_interval(np.ones(8), np.ones(8, dtype=bool), np.arange(8), 42)
    assert np.isnan(lo) and np.isnan(hi)


def test_frozen_cap_and_conformal_order_statistic():
    from scripts.v9_unsw_development import select, conformal_cut

    y = np.array([0, 1, 0, 1])
    p = np.array([0.4, 0.7, 0.2, 0.4])
    assert select(y, p, 0.1) == 0.7
    assert select(y, np.full(4, 0.5), 0.1) is None
    assert conformal_cut(np.array([0.1, 0.2]), 0.1) == 1
    assert conformal_cut(np.array([0.5, 0.8, 0.1]), 0.5) == 0.5


def test_clock_perturbation_preserves_directional_constraints():
    import pandas as pd
    from scripts.v9_unsw_regression import perturb

    clean = pd.DataFrame(
        dict(
            first_seen_ms=[10, 20],
            src2dst_duration_ms=[0, 1],
            bidirectional_duration_ms=[1, 2],
            protocol=[6, 17],
        )
    )
    noisy = perturb(clean, 11)
    assert noisy.first_seen_ms.equals(clean.first_seen_ms)
    assert noisy.protocol.equals(clean.protocol)
    assert noisy.src2dst_duration_ms.iloc[0] == 0
    np.testing.assert_allclose(
        noisy.src2dst_duration_ms / noisy.bidirectional_duration_ms, [0, 0.5]
    )


def test_temporal_results_replay_if_available():
    import pandas as pd
    import json
    from scripts.v9_integrity import OUT, digest
    from scripts.v9_development import metrics

    if not (OUT / "unsw_classifier.csv").exists():
        pytest.skip("UNSW temporal outputs unavailable")
    parts = json.loads((OUT / "unsw_split.json").read_text())
    assert len({r["sha256"] for r in parts}) == 8
    assert all(a["end"] < b["start"] for a, b in zip(parts, parts[1:]))
    d = pd.read_csv(OUT / "unsw_classifier.csv", float_precision="round_trip")
    assert len(d) == 12 and not d.duplicated(["seed", "capture", "source_cap"]).any()
    for row in d.itertuples():
        settings = json.loads((OUT / f"unsw_freeze_{row.seed}.json").read_text())
        assert settings["split_sha256"] == digest(OUT / "unsw_split.json")
        assert row.threshold == settings["cuts"][str(row.source_cap)]
        pred = pd.read_parquet(OUT / f"unsw_dev_{row.capture}_{row.seed}.parquet")
        assert pred.flow_id.is_unique
        m = metrics(pred.y.to_numpy(), pred.p.to_numpy(), row.threshold)
        for k, v in m.items():
            assert getattr(row, k) == pytest.approx(v)

"""Engineering tests on synthetic rows. They are not scientific evidence."""
import zipfile

import numpy as np
import pandas as pd
import pytest

from src.data.ip_bytes import unsw_ip_bytes
from src.xids.data import PRIMITIVES
from src.xids.external import nidd
from src.xids.features import NAMES, features

LABELS = ["Label", "Attack Type", "Attack Tool"]


def frame(*rows):
    return pd.DataFrame(rows, columns=nidd.REQUIRED)


def test_ethernet_header_is_removed_and_direction_kept():
    d, _ = nidd.convert(frame([1.5, "tcp", 2, 3, 2 * 74, 3 * 1014]))
    assert d[PRIMITIVES].iloc[0].tolist() == [1.5, 2, 3, 120, 3000, 0]


def test_floor_matches_existing_rule_for_padding_and_absent_direction():
    d, _ = nidd.convert(frame([0.0, "udp", 1, 0, 42, 0]))
    assert d[["fwd_bytes", "bwd_bytes", "is_udp"]].iloc[0].tolist() == [46, 0, 1]


def test_parity_with_unsw_adapter_for_the_same_ip_bytes():
    d, _ = nidd.convert(frame([2.0, "tcp", 4, 4, 4 * 114, 4 * 214]))
    ip = unsw_ip_bytes([400, 800], [6, 6])
    expected = features(np.array([[2.0, 4, 4, ip[0], ip[1], 0]]))
    assert np.array_equal(features(d[PRIMITIVES].to_numpy(float)), expected) and expected.shape[1] == len(NAMES)


def test_zero_duration_and_zero_reply_are_finite():
    d, _ = nidd.convert(frame([0.0, "tcp", 1, 0, 54, 0]))
    x = features(d[PRIMITIVES].to_numpy(float))
    assert np.isfinite(x).all() and x[0, NAMES.index("no_reply")] == 1


def test_missing_column_is_an_error():
    with pytest.raises(ValueError, match="DstBytes"):
        nidd.convert(frame([1, "tcp", 1, 1, 60, 60]).drop(columns="DstBytes"))


def test_exclusions_are_counted_by_reason():
    d, audit = nidd.convert(frame([1, "TCP ", 1, 1, 60, 60], [1, "icmp", 1, 1, 60, 60], [1, "tcp", "x", 1, 60, 60],
                                  [-1, "udp", 1, 1, 60, 60], [1, "udp", 0, 0, 0, 0], [1, "tcp", 2, 1, 20, 60]))
    assert audit["other_protocol_rows"] == 1 and audit["invalid_or_missing_rows"] == 4 and d.row_id.tolist() == [0]


def test_copy_limit_and_row_ids_are_deterministic():
    raw = frame(*[[0, "udp", 1, 0, 60, 0]] * 50, [1, "tcp", 1, 1, 60, 60])
    a, audit = nidd.convert(raw)
    b, _ = nidd.convert(raw)
    assert len(a) == 21 and audit["duplicate_rows"] == 49 and a.equals(b) and a.row_id.is_unique


def record(start, last, dur, cause, sport="1000", offset=0, packets=1, proto="udp", dport=None):
    return dict(Dur=dur, Proto=proto, SrcPkts=packets, DstPkts=0, SrcBytes=60 * packets, DstBytes=0, StartTime=start, LastTime=last,
                SrcAddr="a", Sport=sport, DstAddr="b", Dport=dport, Cause=cause, Offset=offset)


def records(*rows):
    return pd.DataFrame([r | dict(Offset=r["Offset"] or i + 1) for i, r in enumerate(rows)])


def test_status_records_join_their_start_and_times_add_up():
    flows, audit = nidd.join(records(record("00:00.0", "00:05.0", 5, "Start"), record("00:00.0", "00:01.0", 1, "Start", sport="2000"),
                                     record("00:06.0", "00:10.0", 4, "Status", packets=3)))
    assert audit["flows"] == 2 and flows.records.tolist() == [2, 1]
    assert flows[["Dur", "SrcPkts", "SrcBytes"]].iloc[0].tolist() == [10, 4, 240]


def test_duration_survives_the_hour_wrap():
    flows, _ = nidd.join(records(record("59:58.0", "59:59.0", 1, "Start"), record("00:01.0", "00:03.0", 2, "Status")))
    assert flows.Dur.tolist() == [5]


def test_new_start_and_new_capture_file_open_new_flows():
    rows = records(record("00:00.0", "00:01.0", 1, "Start", offset=100), record("00:02.0", "00:03.0", 1, "Start", offset=200),
                   record("00:04.0", "00:05.0", 1, "Status", offset=50))
    flows, audit = nidd.join(rows)
    assert audit == dict(records=3, flows=3, captures=2, continuations_without_start=1) and flows.capture.tolist() == [0, 0, 1]


def test_unreadable_record_rejects_the_whole_flow():
    rows = records(record("00:00.0", "00:01.0", 1, "Start"), record("00:02.0", "00:03.0", "x", "Status"))
    d, audit = nidd.convert(nidd.join(rows)[0])
    assert len(d) == 0 and audit["invalid_or_missing_rows"] == 1


def test_labels_are_never_loaded(tmp_path):
    raw = records(record("00:00.0", "00:01.0", 1, "Start")).assign(**{c: "secret" for c in LABELS})
    with zipfile.ZipFile(tmp_path / "c.zip", "w") as z:
        z.writestr(nidd.MEMBER, raw.to_csv(index=False))
    loaded = nidd.read(tmp_path / "c.zip")
    assert sorted(loaded.columns) == sorted(nidd.SOURCE)
    assert list(nidd.convert(nidd.join(loaded)[0])[0].columns) == PRIMITIVES + ["group", "row_id"]

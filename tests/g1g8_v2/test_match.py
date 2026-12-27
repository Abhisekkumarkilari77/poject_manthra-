import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from xids2.label_match import match_events  # noqa: E402


def flows(rows):
    return pd.DataFrame(rows, columns=["protocol", "src_ip", "src_port", "dst_ip", "dst_port", "start", "end"])


def events(rows):
    return pd.DataFrame(rows, columns=["protocol", "src_ip", "src_port", "dst_ip", "dst_port", "start", "end", "category"])


F = flows([[6, "a", 1, "b", 2, 100.0, 110.0], [6, "a", 1, "b", 2, 500.0, 501.0], [17, "c", 3, "d", 4, 100.0, 101.0]])


def test_either_direction_and_time_overlap():
    hit_events, flow_categories = match_events(F, events([[6, "b", 2, "a", 1, 105, 106, "Exploits"]]), tolerance=1)
    assert list(hit_events) == [True]
    assert list(flow_categories) == [1, 0, 0]


def test_outside_tolerance_or_wrong_protocol_does_not_match():
    e = events([[6, "a", 1, "b", 2, 112, 113, "Exploits"], [6, "c", 3, "d", 4, 100, 101, "DoS"]])
    hit_events, flow_categories = match_events(F, e, tolerance=1)
    assert list(hit_events) == [False, False]
    assert list(flow_categories) == [0, 0, 0]


def test_two_categories_on_one_flow_is_a_conflict():
    e = events([[17, "c", 3, "d", 4, 100, 101, "DoS"], [17, "c", 3, "d", 4, 101, 102, "Fuzzers"],
                [6, "a", 1, "b", 2, 100, 101, "DoS"], [6, "a", 1, "b", 2, 101, 102, "DoS"]])
    _, flow_categories = match_events(F, e, tolerance=1)
    assert list(flow_categories) == [1, 0, 2]

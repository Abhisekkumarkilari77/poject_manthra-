import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from xids2.features import host_counts  # noqa: E402


def test_host_counts_use_only_earlier_flows_inside_the_window():
    d = pd.DataFrame({"start": [100.0, 0.0, 30.0, 31.0], "src_ip": ["a", "a", "a", "b"],
                      "dst_ip": ["x", "x", "y", "x"], "dst_port": [80, 80, 22, 80]})
    c = host_counts(d, 60)
    assert c.values.tolist() == [[0, 0, 0, 0], [0, 0, 0, 0], [1, 1, 1, 0], [0, 0, 0, 1]]

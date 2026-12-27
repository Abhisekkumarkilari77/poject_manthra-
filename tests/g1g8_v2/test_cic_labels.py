import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from xids2.cic_labels import event_windows  # noqa: E402


def test_local_minute_becomes_utc_window():
    start, end = event_windows(pd.Series(["7/7/2017 8:59", "7/7/2017 3:30", "7/7/2017 12:59"]), pd.Series([2e6, -5, 0]))
    assert [str(pd.to_datetime(t, unit="s")) for t in start] == ["2017-07-07 11:59:00", "2017-07-07 18:30:00", "2017-07-07 15:59:00"]
    assert list(end - start) == [62, 60, 60]

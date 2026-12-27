"""Turn CICFlowMeter's timestamp text into event windows in epoch seconds."""
import pandas as pd


def event_windows(timestamp: pd.Series, duration_us: pd.Series, utc_offset_hours: int = -3):
    """Timestamps are local, to the minute, on a 12-hour clock with no AM/PM; the captures ran 9:00 to 17:00."""
    text = timestamp.astype(str).str.strip().str.replace(r"^(\S+ \d+:\d+):\d+$", r"\1", regex=True)
    local = pd.to_datetime(text, format="%d/%m/%Y %H:%M")
    local = local + pd.to_timedelta(local.dt.hour.between(1, 7) * 12, unit="h")
    start = (local - pd.Timedelta(hours=utc_offset_hours) - pd.Timestamp("1970-01-01")).dt.total_seconds()
    return start, start + 60 + duration_us.clip(lower=0) / 1e6

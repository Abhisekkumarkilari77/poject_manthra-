"""Match ground-truth attack events to rebuilt flows. Times are epoch seconds."""
import numpy as np
import pandas as pd

KEY = ["protocol", "a", "b"]


def _keyed(d: pd.DataFrame) -> pd.DataFrame:
    """Direction-free key: the two address:port endpoints in sorted order."""
    src = d.src_ip.astype(str) + ":" + d.src_port.astype("int64").astype(str)
    dst = d.dst_ip.astype(str) + ":" + d.dst_port.astype("int64").astype(str)
    swap = src > dst
    return pd.DataFrame({"protocol": d.protocol.to_numpy(), "a": np.where(swap, dst, src), "b": np.where(swap, src, dst),
                         "start": d.start.to_numpy(dtype=float), "end": d.end.to_numpy(dtype=float),
                         "row": np.arange(len(d))})


def match_events(flows: pd.DataFrame, events: pd.DataFrame, tolerance: float):
    """Return (event matched at all, number of distinct attack categories on each flow)."""
    e = _keyed(events)
    e["category"] = events.category.to_numpy()
    m = _keyed(flows).merge(e, on=KEY, suffixes=("_f", "_e"))
    m = m[(m.start_f <= m.end_e + tolerance) & (m.start_e <= m.end_f + tolerance)]
    hit = np.zeros(len(events), dtype=bool)
    hit[m.row_e.to_numpy()] = True
    categories = np.zeros(len(flows), dtype=int)
    counts = m.groupby("row_f").category.nunique()
    categories[counts.index.to_numpy()] = counts.to_numpy()
    return hit, categories

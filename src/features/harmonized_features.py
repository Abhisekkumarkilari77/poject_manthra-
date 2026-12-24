"""Harmonized F_COMMON_V2 feature contract across CIC-IDS2017, UNSW-NB15, and ToN-IoT."""

from __future__ import annotations

import numpy as np
import pandas as pd

F_COMMON_V2_COLUMNS = [
    "flow_duration_s",
    "fwd_packets",
    "bwd_packets",
    "fwd_bytes",
    "bwd_bytes",
    "total_packets",
    "total_bytes",
    "mean_packet_bytes",
    "packet_rate",
    "byte_rate",
    "fwd_bwd_pkt_ratio",
    "fwd_bwd_byte_ratio",
    "log_duration_s",
    "log_total_bytes",
]

RAW_COLUMN_MAP = {
    "cic": {
        "duration": "Flow Duration",
        "duration_scale": 1e-6,
        "fwd_pkts": "Total Fwd Packets",
        "bwd_pkts": "Total Backward Packets",
        "fwd_bytes": "Total Length of Fwd Packets",
        "bwd_bytes": "Total Length of Bwd Packets",
    },
    "unsw": {
        "duration": "dur",
        "duration_scale": 1.0,
        "fwd_pkts": "spkts",
        "bwd_pkts": "dpkts",
        "fwd_bytes": "sbytes",
        "bwd_bytes": "dbytes",
    },
    "ton": {
        "duration": "duration",
        "duration_scale": 1.0,
        "fwd_pkts": "src_pkts",
        "bwd_pkts": "dst_pkts",
        "fwd_bytes": "src_bytes",
        "bwd_bytes": "dst_bytes",
    },
}


def extract_f_common_v2(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Transform a raw dataset chunk into harmonized F_COMMON_V2 features.

    WARNING: the byte columns are not in one unit (CIC and ToN-IoT count payload, UNSW counts IP bytes).
    Kept unchanged to reproduce older results. New work should use src/data/ip_bytes.py.
    """
    ds = dataset.lower()
    if ds not in RAW_COLUMN_MAP:
        raise ValueError(f"Unsupported dataset: {dataset}")
    spec = RAW_COLUMN_MAP[ds]
    cols = {str(c).strip(): c for c in df.columns}

    def _col(key: str) -> np.ndarray:
        raw_name = spec[key].strip()
        if raw_name not in cols:
            raise KeyError(f"Missing column '{raw_name}' for dataset '{ds}'")
        arr = pd.to_numeric(df[cols[raw_name]], errors="coerce").to_numpy(dtype=np.float64)
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    dur = np.maximum(1e-6, _col("duration") * float(spec["duration_scale"]))
    fp = np.maximum(0.0, _col("fwd_pkts"))
    bp = np.maximum(0.0, _col("bwd_pkts"))
    fb = np.maximum(0.0, _col("fwd_bytes"))
    bb = np.maximum(0.0, _col("bwd_bytes"))

    tp = fp + bp
    tb = fb + bb
    mean_pkt = tb / np.maximum(1.0, tp)
    pkt_rate = tp / dur
    byte_rate = tb / dur
    pkt_ratio = fp / np.maximum(1.0, bp)
    byte_ratio = fb / np.maximum(1.0, bb)

    return pd.DataFrame(
        {
            "flow_duration_s": dur,
            "fwd_packets": fp,
            "bwd_packets": bp,
            "fwd_bytes": fb,
            "bwd_bytes": bb,
            "total_packets": tp,
            "total_bytes": tb,
            "mean_packet_bytes": mean_pkt,
            "packet_rate": pkt_rate,
            "byte_rate": byte_rate,
            "fwd_bwd_pkt_ratio": pkt_ratio,
            "fwd_bwd_byte_ratio": byte_ratio,
            "log_duration_s": np.log1p(dur),
            "log_total_bytes": np.log1p(tb),
        }
    )

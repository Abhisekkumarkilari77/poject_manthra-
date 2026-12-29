"""Read-only access to the tables of study c2. The formulas and the lane rule are copies, so nothing outside this folder is imported.

Copied from src/xids/features.py (features) and research/g1_g8_c2/campaign.py (lane, line 'lane = ...').
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
TABLES = HERE.parent / "results/g1g8_v2/c2/data"
NAMES = ["log_duration", "log_fwd_packets", "log_bwd_packets", "log_fwd_bytes", "log_bwd_bytes", "fwd_mean_size", "bwd_mean_size",
         "log_packet_rate", "log_byte_rate", "fwd_packet_share", "fwd_byte_share", "no_reply", "is_udp"]


def features(p):
    duration, fp, bp, fb, bb, udp = np.asarray(p, dtype=float).T
    packets, volume = fp + bp, fb + bb
    clock = np.maximum(duration, 1e-3)
    return np.column_stack([
        np.log1p(duration), np.log1p(fp), np.log1p(bp), np.log1p(fb), np.log1p(bb),
        np.divide(fb, fp, out=np.zeros_like(fb), where=fp > 0) / 1500, np.divide(bb, bp, out=np.zeros_like(bb), where=bp > 0) / 1500,
        np.log1p(packets / clock), np.log1p(volume / clock), fp / packets, fb / np.maximum(volume, 1), bp == 0, udp,
    ]).astype(np.float32)


def lane(group, seed):
    return pd.util.hash_array(group ^ np.uint64(seed * 7919 + 1)) % 10 < 1


def table(name):
    with np.load(TABLES / f"{name}.npz") as z:
        return dict(x=features(z["p"]), y=z["y"].astype(int), family=z["family"], group=z["group"])


def split(t, seed, train_flows, scored_flows):
    """(training rows from the lane, scored rows outside it): whole flow groups stay on one side."""
    rng, inside = np.random.default_rng([seed, 101]), lane(t["group"], seed)
    draw = lambda rows, n: rng.choice(rows, min(len(rows), n), replace=False)
    return draw(np.flatnonzero(inside), train_flows), draw(np.flatnonzero(~inside), scored_flows)

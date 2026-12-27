"""Feature tables from rebuilt flows. Addresses, ports and times are used only to count earlier connections."""
from collections import Counter, deque

import numpy as np
import pandas as pd

from xids.features import NAMES as OLD_NAMES, features as old_features

SIDES = ("bidirectional", "src2dst", "dst2src")
FLAGS = ("syn", "ack", "psh", "rst", "fin", "urg")


def host_counts(d: pd.DataFrame, window: float) -> pd.DataFrame:
    """For each flow, what its hosts did in the window before it started. Earlier flows only."""
    order = np.argsort(d.start.to_numpy(), kind="stable")
    start, src = d.start.to_numpy(), d.src_ip.to_numpy()
    dst, port = d.dst_ip.to_numpy(), d.dst_port.to_numpy()
    out = np.zeros((len(d), 4), dtype=np.float32)
    recent, from_src, to_dst, pairs, ports = deque(), Counter(), Counter(), {}, {}
    for i in order:
        while recent and start[recent[0]] < start[i] - window:
            j = recent.popleft()
            from_src[src[j]] -= 1
            to_dst[dst[j]] -= 1
            for table, value in ((pairs, dst[j]), (ports, port[j])):
                table[src[j]][value] -= 1
                if not table[src[j]][value]:
                    del table[src[j]][value]
        out[i] = (from_src[src[i]], len(pairs.get(src[i], ())), len(ports.get(src[i], ())), to_dst[dst[i]])
        recent.append(i)
        from_src[src[i]] += 1
        to_dst[dst[i]] += 1
        pairs.setdefault(src[i], Counter())[dst[i]] += 1
        ports.setdefault(src[i], Counter())[port[i]] += 1
    return pd.DataFrame(out, columns=["src_recent_flows", "src_recent_hosts", "src_recent_ports", "dst_recent_flows"])


def tables(d: pd.DataFrame, header: int, window: float):
    """Return (old 13 features, new features) for TCP and UDP flows that carry nfstream's columns."""
    ip_bytes = {s: np.maximum(d[f"{s}_bytes"] - header * d[f"{s}_packets"], 0) for s in SIDES}
    udp = (d.protocol == 17).astype(float)
    primitives = np.column_stack([d.bidirectional_duration_ms / 1000, d.src2dst_packets, d.dst2src_packets,
                                  ip_bytes["src2dst"], ip_bytes["dst2src"], udp])
    old = pd.DataFrame(old_features(primitives), columns=OLD_NAMES)
    new = {"log_duration": np.log1p(d.bidirectional_duration_ms / 1000).to_numpy(), "is_udp": udp.to_numpy()}
    for s in SIDES:
        seen = d[f"{s}_packets"] > 0
        new[f"{s}_log_packets"] = np.log1p(d[f"{s}_packets"]).to_numpy()
        new[f"{s}_log_bytes"] = np.log1p(ip_bytes[s]).to_numpy()
        for k in ("min", "mean", "max"):
            new[f"{s}_{k}_size"] = np.where(seen, np.maximum(d[f"{s}_{k}_ps"] - header, 0), 0)
        new[f"{s}_std_size"] = d[f"{s}_stddev_ps"].to_numpy()
        for k in ("min", "mean", "stddev", "max"):
            new[f"{s}_{k}_gap"] = np.log1p(d[f"{s}_{k}_piat_ms"]).to_numpy()
        for flag in FLAGS:
            new[f"{s}_{flag}_share"] = (d[f"{s}_{flag}_packets"] / np.maximum(d[f"{s}_packets"], 1)).to_numpy()
    new = pd.DataFrame(new).astype(np.float32)
    counts = host_counts(d.reset_index(drop=True), window)
    return old, pd.concat([new, np.log1p(counts)], axis=1)

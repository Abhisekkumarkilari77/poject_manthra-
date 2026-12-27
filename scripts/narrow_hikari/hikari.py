"""HIKARI-2021 flows without labels, and labels of asked rows only.

    python scripts/narrow_hikari/hikari.py <archive.zip> <new output folder>
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/external_iot23")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import audit  # noqa: E402  (scripts/external_iot23/audit.py: cleaning)
from src.xids.data import PRIMITIVES  # noqa: E402
from src.xids.external import iot23  # noqa: E402  (keep, signature)

COLUMNS = ["originh", "flow_duration", "fwd_pkts_tot", "bwd_pkts_tot", "fwd_header_size_tot", "bwd_header_size_tot",
           "fwd_header_size_min", "bwd_header_size_min", "fwd_pkts_payload.tot", "bwd_pkts_payload.tot", "flow_SYN_flag_count", "flow_ACK_flag_count"]


def chunks(archive, columns):
    """Chunks of the asked columns only. The index is the data row number."""
    with zipfile.ZipFile(archive) as z:
        name = next(n for n in z.namelist() if n.endswith(".csv"))
        with z.open(name) as f:
            yield from pd.read_csv(f, usecols=columns, chunksize=200_000, encoding="utf-8-sig")


def raw(c):
    """One chunk in the layout audit.clean reads."""
    tcp = (c.flow_SYN_flag_count + c.flow_ACK_flag_count) > 0
    udp = ~tcp & (c[["fwd_header_size_min", "bwd_header_size_min"]].max(axis=1) == 8)
    ip = np.where(c.originh.astype(str).str.contains(":"), 40, 20)
    side = lambda s: c[f"{s}_pkts_payload.tot"] + c[f"{s}_header_size_tot"] + ip * c[f"{s}_pkts_tot"]
    out = pd.DataFrame(dict(ts=c.index.astype(str), proto=np.where(tcp, "tcp", np.where(udp, "udp", "other")), duration=c.flow_duration,
                            orig_pkts=c.fwd_pkts_tot, orig_ip_bytes=side("fwd"), resp_pkts=c.bwd_pkts_tot, resp_ip_bytes=side("bwd")), index=c.index)
    return out.astype(str)


def extract(archive):
    """Usable tcp/udp flows, at most 20 copies of one flow. Label columns are never parsed."""
    parts, totals = [], {}
    for c in chunks(archive, COLUMNS):
        d, counts, _, _ = audit.clean(raw(c))
        for key, value in counts.items():
            totals[key] = totals.get(key, 0) + value
        uid = d.index.to_numpy(np.int64)
        parts.append(d.assign(uid=uid, ts=uid.astype(float), group=iot23.signature(d), priority=pd.util.hash_array(uid)))
    d = pd.concat(parts, ignore_index=True)
    d = iot23.keep(None, d, len(d)).sort_values("uid", kind="stable")
    return d[["uid", "ts", *PRIMITIVES, "group"]].reset_index(drop=True), totals


def labels(archive, rows: np.ndarray) -> np.ndarray:
    """1 = attack, of exactly the data rows asked, in the same order."""
    found = []
    for c in chunks(archive, ["Label"]):
        found.append(c.Label[c.index.isin(rows)])
    got = pd.concat(found).reindex(rows)
    if got.isna().any() or not got.isin([0, 1]).all():
        raise ValueError("unknown or missing label")
    return got.to_numpy(int)


if __name__ == "__main__":
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=False)
    table, counts = extract(sys.argv[1])
    table.to_parquet(out / "features.parquet", index=False)
    (out / "audit.json").write_text(json.dumps(dict(labels_parsed=False, **counts, flows=len(table), udp_kept=int(table.is_udp.sum()),
                                                    signatures=int(table.group.nunique())), indent=1))
    print((out / "audit.json").read_text())

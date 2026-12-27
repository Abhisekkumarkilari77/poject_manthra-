"""IoT-23 flows for the one-time test: a label-free capped sample, and labels of asked flows only."""
from __future__ import annotations

import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/external_iot23"))
import audit  # noqa: E402  (scripts/external_iot23/audit.py: reader and cleaning of the label-free check)

from src.xids.data import PRIMITIVES  # noqa: E402

PER_CAPTURE, COPIES, SALT = 20_000, 20, 20261227
audit.WANT = ["ts", "proto", "duration", "orig_pkts", "orig_ip_bytes", "resp_pkts", "resp_ip_bytes", "uid"]


def members(archive):
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if member.isfile() and member.name.endswith("conn.log.labeled"):
                name = member.name.split("/")[-3] if member.name.count("/") > 1 else member.name
                yield name, tar.extractfile(member)


def signature(d):
    return pd.util.hash_pandas_object(d[PRIMITIVES].round(6), index=False).to_numpy()


def keep(buffer, chunk, size=PER_CAPTURE):
    """The `size` rows of lowest random priority, with at most COPIES of one signature. Same result for any chunking."""
    d = pd.concat([buffer, chunk], ignore_index=True) if buffer is not None else chunk
    d = d.sort_values(["priority", "uid"], kind="stable")
    return d[d.groupby("group").cumcount() < COPIES].head(size)


def extract(archive, size=PER_CAPTURE):
    """One table of at most `size` usable tcp/udp flows per capture. Label columns are never parsed."""
    parts, rows = [], {}
    for name, stream in members(archive):
        buffer = None
        for chunk in audit.read_log(stream):
            d, counts, _, _ = audit.clean(chunk[audit.WANT[:-1]])
            d = d.assign(uid=chunk.uid.loc[d.index].to_numpy(), ts=pd.to_numeric(chunk.ts.loc[d.index]).to_numpy(), group=signature(d))
            d["priority"] = pd.util.hash_array(d.uid.to_numpy(object)) ^ np.uint64(SALT * 0x9E3779B97F4A7C15 % 2 ** 64)
            buffer = keep(buffer, d, size)
            rows[name] = rows.get(name, 0) + counts["usable"]
        if buffer is not None and len(buffer):
            parts.append(buffer.assign(capture=name))
        print(name, rows.get(name, 0), 0 if buffer is None else len(buffer), flush=True)
    d = pd.concat(parts, ignore_index=True)
    d = keep(None, d, len(d)).sort_values(["capture", "ts", "uid"], kind="stable")
    return d[["capture", "uid", "ts", *PRIMITIVES, "group"]].reset_index(drop=True), rows


def labels(archive, wanted: pd.DataFrame) -> pd.DataFrame:
    """y (1 = Malicious) and detailed label of exactly the flows in wanted (columns capture, uid), in the same order."""
    ask = {c: {u.encode() for u in g.uid} for c, g in wanted.groupby("capture")}
    found = {}
    for name, stream in members(archive):
        todo = ask.get(name)
        if not todo:
            continue
        for line in stream:
            if line.startswith(b"#"):
                continue
            uid = line.split(b"\t", 2)
            if len(uid) > 1 and uid[1] in todo:
                words = line.split()
                label = words[-2].decode().lower()
                if label not in ("benign", "malicious"):
                    raise ValueError(f"{name}: unknown label {label!r}")
                found[name, uid[1].decode()] = (int(label == "malicious"), words[-1].decode())
        print("labels", name, len(todo), flush=True)
    keys = list(zip(wanted.capture, wanted.uid))
    missing = [k for k in keys if k not in found]
    if missing:
        raise ValueError(f"{len(missing)} asked flows have no label")
    return pd.DataFrame([found[k] for k in keys], columns=["y", "family"])

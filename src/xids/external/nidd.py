"""5G-NIDD (Argus records, fields-preserved file) to the six primitives of src.xids.features. Labels are never loaded.

Records are joined back into flows: within one capture file, `Status` and `Shutdown` records continue the latest flow
with the same addresses, ports and protocol; a `Start` record opens a new one. Addresses, ports and times serve only for
joining and are not in the output. Times were saved as mm:ss, so durations are accumulated from short steps.

LINK_HEADER is empirical: the smallest TCP and UDP packets are exactly 54 and 42 bytes, that is, IP minimum (40, 28)
plus a 14-byte Ethernet header. Neither the README nor the dataset paper defines the byte fields.
"""
from __future__ import annotations

import zipfile

import numpy as np
import pandas as pd

from src.xids.data import PRIMITIVES, config

REQUIRED = ["Dur", "Proto", "SrcPkts", "DstPkts", "SrcBytes", "DstBytes"]
NUMERIC = [c for c in REQUIRED if c != "Proto"]
LINK_HEADER = 14


def convert(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Features only, in input row order. `row_id` is the position of the record in the source file."""
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    cfg = config()["population"]
    d = raw[NUMERIC].apply(pd.to_numeric, errors="coerce")
    d.columns = ["duration_s", "fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes"]  # Src is the initiator
    d["row_id"] = np.arange(len(raw))
    protocol = raw.Proto.astype(str).str.strip().str.lower()
    keep = protocol.isin(cfg["protocols"]).to_numpy()
    audit = dict(rows=len(raw), other_protocol_rows=int((~keep).sum()))
    d, protocol = d[keep].copy(), protocol[keep]
    d["is_udp"] = (protocol == "udp").to_numpy(int)
    values = d[PRIMITIVES].to_numpy(float)
    valid = np.isfinite(values).all(1) & (values >= 0).all(1) & (values[:, 1] + values[:, 2] > 0)
    for side in ("fwd", "bwd"):  # fewer bytes than the link headers alone would be corrupt
        valid &= (d[side + "_bytes"] >= LINK_HEADER * d[side + "_packets"]).to_numpy()
    audit["invalid_or_missing_rows"] = int((~valid).sum())
    d = d[valid].reset_index(drop=True)
    for side in ("fwd", "bwd"):  # same floor as data.build
        packets = d[side + "_packets"]
        d[side + "_bytes"] = np.where(packets > 0, np.maximum(d[side + "_bytes"] - LINK_HEADER * packets, cfg["minimum_packet_size"] * packets), 0)
    d["group"] = pd.util.hash_pandas_object(d[PRIMITIVES].round(6), index=False).to_numpy()
    audit.update(duplicate_rows=int(d.group.duplicated().sum()), signatures=int(d.group.nunique()))
    order = np.random.default_rng(0).permutation(len(d))
    rank = d.iloc[order].groupby("group").cumcount().reindex(d.index)
    d = d[rank < cfg["maximum_flows_per_signature"]].reset_index(drop=True)
    audit["kept_rows"] = len(d)
    return d[PRIMITIVES + ["group", "row_id"]], audit


KEY = ["SrcAddr", "Sport", "DstAddr", "Dport", "Proto"]
SOURCE = REQUIRED + ["StartTime", "LastTime", "SrcAddr", "Sport", "DstAddr", "Dport", "Cause", "Offset"]
MEMBER = "BTS1_BTS2_fields_preserved.csv"


def read(path) -> pd.DataFrame:
    """Only the listed traffic columns are parsed."""
    with zipfile.ZipFile(path) as z:
        return pd.read_csv(z.open(MEMBER), usecols=SOURCE, low_memory=False)


def _seconds(text: pd.Series) -> np.ndarray:
    m = text.astype(str).str.extract(r"^(\d+):(\d+(?:\.\d+)?)$")
    if m.isna().any().any():
        raise ValueError("Time is not in mm:ss form")
    return (m[0].astype(float) * 60 + m[1].astype(float)).to_numpy()


def join(records: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """One row per flow, in order of first record. `first_record` is its position in the source file."""
    missing = [c for c in SOURCE if c not in records.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    d = records.reset_index(drop=True)
    capture = (d.Offset.diff() < 0).cumsum().rename("capture")  # the file offset restarts with each capture file
    conversation = [capture, *(d[c].astype(object).fillna("").astype(str) for c in KEY)]
    start = d.Cause.astype(str).str.strip().eq("Start")
    opens = start | (d.groupby(conversation, sort=False).cumcount() == 0)
    flow = pd.Series(np.where(opens, np.arange(len(d)), np.nan)).groupby(conversation, sort=False).ffill().astype(int)
    begin, end = _seconds(d.StartTime), _seconds(d.LastTime)
    pause = (pd.Series(begin) - pd.Series(end).groupby(flow).shift() + 1800) % 3600 - 1800  # NaN on the first record
    values = d[NUMERIC].apply(pd.to_numeric, errors="coerce")
    values["Dur"] = values.Dur + pause.fillna(0)
    out = values.groupby(flow).sum(min_count=1)
    broken = values.isna().any(axis=1).groupby(flow).any()
    out.loc[broken.to_numpy()] = np.nan  # a flow with an unreadable record is rejected, not partly summed
    out["Dur"] = np.maximum(out.Dur, values.Dur.groupby(flow).first())
    out["Proto"] = d.Proto.groupby(flow).first()
    out["capture"] = capture.groupby(flow).first()
    out["records"] = flow.value_counts(sort=False)
    out["first_record"] = out.index
    audit = dict(records=len(d), flows=len(out), captures=int(capture.nunique()), continuations_without_start=int((opens & ~start).sum()))
    return out.reset_index(drop=True), audit

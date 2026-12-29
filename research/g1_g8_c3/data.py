"""Flow tables of campaign c3: the 13 old inputs plus up to 20 richer ones. usage: data.py agree|cic|unsw|hikari

Plan: docs/G1_G8_PLAN_C3.md. No step here reads a label of a sealed flow group. `agree` and the UNSW link read no label.
"""
from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from src.xids import data as base  # noqa: E402
from src.xids.features import features  # noqa: E402

OUT = ROOT / "results/g1g8_v2/c3"
SHARED, RAW = OUT / "data", ROOT / "Data_sets/raw_v2/flows"
IP = 20
SIZE = [f"{s}_size_{k}" for s in ("fwd", "bwd") for k in ("min", "max", "std")]
GAP = [f"{s}_gap_{k}" for s in ("fwd", "bwd", "flow") for k in ("mean", "std", "max")]
FLAG = [f"{f}_share" for f in ("syn", "fin", "rst", "psh", "ack")]
ADDED = SIZE + GAP + FLAG  # IP bytes, milliseconds, share of all packets
HOW_MANY = {"min": 1, "max": 1, "std": 2}  # packets needed before a size value means anything


def needs(name):
    """(side, packets) a flow must have for this input to be defined."""
    side, kind, *rest = name.split("_")
    if kind == "size":
        return side, HOW_MANY[rest[0]]
    if kind == "gap":
        return side, 3 if rest[0] == "std" else 2
    return "flow", 1


def blank_undefined(d, packets):
    """0 where the flow has too few packets, in every tool the same way."""
    for c in ADDED:
        side, n = needs(c)
        d[c] = np.where(packets[side] >= n, np.nan_to_num(d[c].to_numpy(float), nan=0.0, posinf=0.0, neginf=0.0), 0).clip(min=0)
    return d


def packet_counts(fwd, bwd):
    fwd, bwd = np.asarray(fwd, float), np.asarray(bwd, float)
    return dict(fwd=fwd, bwd=bwd, flow=fwd + bwd)


def from_payload(c, sizes, gaps, flags, header, packets, udp):
    """CICFlowMeter-style columns (payload bytes, microseconds, counts) to the common units.

    UDP headers count 8 bytes, as in src/data/ip_bytes.py; the CSV header column is wrong for UDP."""
    out = {}
    for s in ("fwd", "bwd"):
        mean_header = np.clip(np.divide(header[s], packets[s], out=np.zeros(len(c)), where=packets[s] > 0), 20, 60)
        mean_header = np.where(udp, 8, mean_header)
        for k in ("min", "max"):
            out[f"{s}_size_{k}"] = c[sizes[s, k]].to_numpy(float) + IP + mean_header
        out[f"{s}_size_std"] = c[sizes[s, "std"]].to_numpy(float)
    for s in ("fwd", "bwd", "flow"):
        for k in ("mean", "std", "max"):
            out[f"{s}_gap_{k}"] = c[gaps[s, k]].to_numpy(float) / 1000
    for f, columns in flags.items():
        out[f"{f}_share"] = c[columns].sum(axis=1).to_numpy(float) / np.maximum(packets["flow"], 1)
    return blank_undefined(pd.DataFrame(out)[ADDED], packets)


CIC = dict(
    sizes={(s, k): f"{t} Packet Length {k.title()}" for s, t in (("fwd", "Fwd"), ("bwd", "Bwd")) for k in ("min", "max", "std")},
    gaps={(s, k): f"{t} IAT {k.title()}" for s, t in (("fwd", "Fwd"), ("bwd", "Bwd"), ("flow", "Flow")) for k in ("mean", "std", "max")},
    flags={f: [f"{f.upper()} Flag Count"] for f in ("syn", "fin", "rst", "psh", "ack")})
CIC_COLUMNS = [*CIC["sizes"].values(), *CIC["gaps"].values(), *(c for v in CIC["flags"].values() for c in v)]
CIC_KEYS = {"Source IP": "src_ip", "Source Port": "src_port", "Destination IP": "dst_ip", "Destination Port": "dst_port",
            "Protocol": "protocol", "Total Fwd Packets": "fwd_packets", "Total Backward Packets": "bwd_packets",
            "Fwd Header Length": "fh", "Bwd Header Length": "bh"}


def cic_added(d):
    packets = packet_counts(d.fwd_packets, d.bwd_packets)
    head = {s: np.maximum(d[c].to_numpy(float), 0) for s, c in (("fwd", "fh"), ("bwd", "bh"))}
    return from_payload(d, CIC["sizes"], CIC["gaps"], CIC["flags"], head, packets, d.protocol.to_numpy() == 17)


def nf_added(d, link):
    """NFStream columns to the common units. `link`: bytes of the capture's link header."""
    packets = packet_counts(d.src2dst_packets, d.dst2src_packets)
    out = {}
    for s, t in (("fwd", "src2dst"), ("bwd", "dst2src")):
        for k in ("min", "max"):
            out[f"{s}_size_{k}"] = d[f"{t}_{k}_ps"].to_numpy(float) - link
        out[f"{s}_size_std"] = d[f"{t}_stddev_ps"].to_numpy(float)
    for s, t in (("fwd", "src2dst"), ("bwd", "dst2src"), ("flow", "bidirectional")):
        for k, n in (("mean", "mean"), ("std", "stddev"), ("max", "max")):
            out[f"{s}_gap_{k}"] = d[f"{t}_{n}_piat_ms"].to_numpy(float)
    for f in ("syn", "fin", "rst", "psh", "ack"):
        out[f"{f}_share"] = d[f"bidirectional_{f}_packets"].to_numpy(float) / np.maximum(packets["flow"], 1)
    return blank_undefined(pd.DataFrame(out)[ADDED], packets)


# Agreement of the two tools on CIC Friday, without labels ---------------------------------------------------------
def compare(a, b, packets):
    rows = {}
    for c in ADDED:
        side, n = needs(c)
        use = packets[side] >= n
        u, v = a[c].to_numpy(float)[use], b[c].to_numpy(float)[use]
        scale = packets["flow"][use] if c.endswith("share") else 1
        slack = np.maximum(0.10 * np.maximum(np.abs(u), np.abs(v)), 1e-9 if c.endswith("share") else 1.0)
        rho = float(spearmanr(u, v).statistic) if len(np.unique(u)) > 1 and len(np.unique(v)) > 1 else 0.0
        close = float((np.abs(u - v) <= slack).mean())
        rows[c] = dict(flows=int(use.sum()), rank_correlation=rho, close_share=close, keep=bool(rho >= 0.90 and close >= 0.80),
                       median_csv=float(np.median(u * scale)), median_capture=float(np.median(v * scale)))
    return rows


def agree():
    z = zipfile.ZipFile(ROOT / "Data_sets/GeneratedLabelledFlows.zip")
    want = set(CIC_KEYS) | set(CIC_COLUMNS)
    parts = []
    for name in z.namelist():
        if "Friday" in name:
            d = pd.read_csv(z.open(name), encoding="latin1", low_memory=False, usecols=lambda c: c.strip() in want)
            d.columns = d.columns.str.strip()
            parts.append(d.dropna(subset=["Source IP"]).rename(columns=CIC_KEYS))
    csv = pd.concat(parts, ignore_index=True)
    nf = pd.read_parquet(RAW / "cic_friday.parquet").rename(columns={"src2dst_packets": "fwd_packets", "dst2src_packets": "bwd_packets"})
    nf = nf[nf.protocol.isin([6, 17])]
    key = ["src_ip", "src_port", "dst_ip", "dst_port", "protocol", "fwd_packets", "bwd_packets"]
    for t in (csv, nf):
        for c in key:
            t[c] = t[c].astype(str) if c.endswith("ip") else t[c].astype(np.int64)
    csv, nf = csv[csv.protocol.isin([6, 17])], nf.copy()
    total = len(csv), len(nf)
    one = lambda t: t[~t.duplicated(key, keep=False)]
    both = one(csv)[key].assign(i=one(csv).index).merge(one(nf)[key].assign(j=one(nf).index), on=key)
    a, b = csv.loc[both.i].reset_index(drop=True), nf.loc[both.j].reset_index(drop=True)
    packets = packet_counts(a.fwd_packets, a.bwd_packets)
    rows = compare(cic_added(a), nf_added(b.rename(columns={"fwd_packets": "src2dst_packets", "bwd_packets": "dst2src_packets"}), 14), packets)
    kept = [c for c in ADDED if rows[c]["keep"]]
    out = dict(rule="rank correlation >= 0.90 and at least 80% of flows within 10%, 1 ms or 1 byte", csv_flows=total[0], capture_flows=total[1],
               paired=len(both), kept=kept, go_on=len(kept) >= 8, inputs=rows, labels_read=False)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "agreement.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(pd.DataFrame(rows).T.to_string(), "\npaired", len(both), "of", total, "kept", len(kept), kept)


# Tables ------------------------------------------------------------------------------------------------------------
def kept():
    a = json.loads((OUT / "agreement.json").read_text())
    assert a["go_on"], "agreement check failed"
    return a["kept"]


def pool_rows(d, name):
    """Position in `d` of every row of the project's pool: the steps of src/xids/data.build, with row numbers kept."""
    cfg = base.config()["population"]
    d = d.assign(position=np.arange(len(d)))
    d = d[d.protocol.isin([6, 17])]
    d["is_udp"] = (d.protocol == 17).astype(int)
    for side in ("fwd", "bwd"):
        d[side + "_bytes"] = np.where(d[side + "_packets"] > 0,
                                      np.maximum(d[side + "_bytes"], cfg["minimum_packet_size"] * d[side + "_packets"]), 0)
    v = d[base.PRIMITIVES].to_numpy(float)
    d = d[np.isfinite(v).all(1) & (v >= 0).all(1) & (v[:, 1] + v[:, 2] > 0) & d.time.notna().to_numpy()].reset_index(drop=True)
    d["group"] = pd.util.hash_pandas_object(d[base.PRIMITIVES].round(6), index=False).to_numpy()
    order = np.random.default_rng(0).permutation(len(d))
    rank = d.iloc[order].groupby("group").cumcount().reindex(d.index)
    d = d[rank < cfg["maximum_flows_per_signature"]].sort_values("time", kind="stable").reset_index(drop=True)
    pool = pd.read_parquet(base.POOL / f"{name}.parquet")
    assert len(d) == len(pool) and (d.group.to_numpy() == pool.group.to_numpy()).all() and (d.time.to_numpy() == pool.time.to_numpy()).all()
    return d.position.to_numpy()


def open_table(name):
    """Open flow groups in time order, from campaign c1. Rows of sealed groups are dropped there."""
    import core
    return core.c1.table(name)


def save(name, added, t, audit):
    names = kept()
    x = np.column_stack([t["x"], added[names].to_numpy(np.float32)]).astype(np.float32)
    x[:, 13:] = np.log1p(x[:, 13:])  # sizes and gaps span several orders of magnitude, like the old inputs
    assert np.isfinite(x).all() and len(x) == len(t["y"])
    SHARED.mkdir(parents=True, exist_ok=True)
    for k, v in dict(x=x, **{k: t[k] for k in ("group", "start", "available", "key", "row") if k in t}, y=np.asarray(t["y"]).astype(np.int8)).items():
        np.save(SHARED / f"{name}_{k}.npy", v)
    audit = dict(flows=len(x), attacks=int(np.sum(t["y"])), medians={n: float(m) for n, m in zip(names, np.median(added[names], axis=0))}, **audit)
    (OUT / f"{name}.json").write_text(json.dumps(audit, indent=1), encoding="utf-8")
    print(name, json.dumps(audit))


def cic():
    want = set(CIC_KEYS) | set(CIC_COLUMNS) | {"Timestamp", "Flow Duration", "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Label"}
    parts = []
    with zipfile.ZipFile(ROOT / "Data_sets/GeneratedLabelledFlows.zip") as z:
        for member in [n for n in z.namelist() if n.endswith(".csv")]:
            d = pd.read_csv(z.open(member), encoding="latin1", low_memory=False, usecols=lambda c: c.strip() in want - {"Source IP", "Destination IP"})
            d.columns = d.columns.str.strip()
            d = d[d.Label.notna()].drop(columns="Label")  # only whether the row is blank is used
            d["time"] = base.cic_time(d.pop("Timestamp"))
            parts.append(d.rename(columns=CIC_KEYS))
    d = pd.concat(parts, ignore_index=True)
    d["duration_s"] = d.pop("Flow Duration") * 1e-6
    for side, payload, header in (("fwd", "Total Length of Fwd Packets", "fh"), ("bwd", "Total Length of Bwd Packets", "bh")):
        d[side + "_bytes"] = base.cic_ip_bytes(d.pop(payload), d[side + "_packets"], d[header], d.protocol)
    at = pool_rows(d[["time", "protocol", "duration_s", "fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes"]], "cic")
    t = open_table("cic")
    save("cic", cic_added(d.iloc[at[t["row"]]].reset_index(drop=True)), t, {})


def link(raw, table, before=1.0, after=2.0):
    """One-to-one pairs (raw position, table position, reversed) with the same endpoints and start time. Whole-second table times."""
    pairs, used_raw, used_table = [], set(), set()
    for turned in (False, True):
        r = raw.assign(i=np.arange(len(raw)))[~np.isin(np.arange(len(raw)), list(used_raw))]
        s = table.assign(j=np.arange(len(table)))[~np.isin(np.arange(len(table)), list(used_table))]
        if turned:
            s = s.rename(columns=dict(src_ip="dst_ip", dst_ip="src_ip", src_port="dst_port", dst_port="src_port",
                                      fwd_packets="bwd_packets", bwd_packets="fwd_packets"))
        m = r.merge(s, on=["src_ip", "src_port", "dst_ip", "dst_port", "protocol"], suffixes=("", "_t"))
        late = m.start - m.start_t
        m = m[(late >= -before) & (late < after)]
        m["cost"] = (m.fwd_packets - m.fwd_packets_t).abs() + (m.bwd_packets - m.bwd_packets_t).abs()
        m = m.sort_values(["cost", "i", "j"], kind="stable")
        ri, tj = set(), set()
        for i, j in zip(m.i.to_numpy(), m.j.to_numpy()):
            if i not in ri and j not in tj:
                ri.add(i), tj.add(j), pairs.append((i, j, turned))
        used_raw |= ri
        used_table |= tj
    return np.array(pairs, dtype=np.int64).reshape(-1, 3)


def unsw():
    names = {0: "src_ip", 1: "src_port", 2: "dst_ip", 3: "dst_port", 4: "proto", 6: "duration_s", 7: "fwd_bytes", 8: "bwd_bytes",
             16: "fwd_packets", 17: "bwd_packets", 28: "start"}  # no label column
    members = json.loads((ROOT / "results/final_gap_resolution_v9/unsw_members.json").read_text())
    parts = []
    with (ROOT / "Data_sets/UNSW-NB15.zip").open("rb") as f:
        for i in range(1, 5):
            (m,) = [x for x in members if x["verified"] and x["member"].endswith(f"/UNSW-NB15_{i}.csv")]
            f.seek(m["offset"])
            parts.append(pd.read_csv(io.BytesIO(f.read(m["bytes"])), header=None, usecols=list(names), encoding="utf-8-sig",
                                     low_memory=False).rename(columns=names))
    d = pd.concat(parts, ignore_index=True)
    d["time"] = pd.to_datetime(d.start, unit="s")
    d["protocol"] = d.pop("proto").str.lower().map({"tcp": 6, "udp": 17}).fillna(0).astype(int)
    for s in ("fwd", "bwd"):
        d[s + "_bytes"] = base.unsw_ip_bytes(d[s + "_bytes"], d.protocol)
    at = pool_rows(d[["time", *(c for c in d if c not in ("time", "start", "src_ip", "dst_ip", "src_port", "dst_port"))]], "unsw")
    for c in ("src_port", "dst_port"):
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(-1).astype(np.int64)
    for c in ("src_ip", "dst_ip"):
        d[c] = d[c].astype(str).str.strip()
    raw = pd.concat([pd.read_parquet(RAW / f"{n}.parquet") for n in (1, 10, 11, 12, 13, 14, 15, 16)], ignore_index=True)
    raw = raw[raw.protocol.isin([6, 17])].reset_index(drop=True)
    r = pd.DataFrame({**{c: raw[c].astype(str) for c in ("src_ip", "dst_ip")}, **{c: raw[c].astype(np.int64) for c in ("src_port", "dst_port", "protocol")},
                      "start": raw.bidirectional_first_seen_ms / 1000, "fwd_packets": raw.src2dst_packets, "bwd_packets": raw.dst2src_packets})
    near = np.flatnonzero(((d.start >= r.start.min() - 2) & (d.start <= r.start.max() + 2) & d.protocol.isin([6, 17])).to_numpy())
    pairs = link(r, d.iloc[near][list(r.columns)].reset_index(drop=True))
    share = len(pairs) / len(r)
    same = (r.fwd_packets + r.bwd_packets).to_numpy()[pairs[:, 0]] == (d.fwd_packets + d.bwd_packets).to_numpy()[near[pairs[:, 1]]]
    audit = dict(raw_flows=len(r), linked=len(pairs), linked_share=share, reversed=int(pairs[:, 2].sum()), same_packet_count_share=float(same.mean()))
    (OUT / "unsw_link.json").write_text(json.dumps(audit | dict(limit=0.90, ok=share >= 0.90, labels_read=False), indent=1), encoding="utf-8")
    print(audit)
    assert share >= 0.90, "stop: fewer than 90% of the flows were linked"
    side = raw.iloc[pairs[:, 0]].reset_index(drop=True)
    turned = pairs[:, 2] == 1
    left, right = [c for c in side if c.startswith("src2dst_")], [c.replace("src2dst_", "dst2src_") for c in side if c.startswith("src2dst_")]
    side.loc[turned, left + right] = side.loc[turned, right + left].to_numpy()
    extra = nf_added(side, 16)
    raw_of = np.full(len(d), -1)
    raw_of[near[pairs[:, 1]]] = np.arange(len(pairs))
    t = open_table("unsw")
    found = raw_of[at[t["row"]]]
    keep = np.flatnonzero(found >= 0)
    save("unsw", extra.iloc[found[keep]].reset_index(drop=True), {k: v[keep] for k, v in t.items()}, audit)


def hikari():
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts/narrow_hikari")]
    import hikari as h
    table = pd.read_parquet(ROOT / "results/final_gap_campaign/hikari_flows_20261227/features.parquet")
    dot = lambda s, k: f"{s}_pkts_payload.{k}"
    sizes = {(s, k): dot(s, k) for s in ("fwd", "bwd") for k in ("min", "max", "std")}
    gaps = {(s, k): f"{s}_iat.{'avg' if k == 'mean' else k}" for s in ("fwd", "bwd", "flow") for k in ("mean", "std", "max")}
    flags = {f: [f"flow_{f.upper()}_flag_count"] for f in ("syn", "fin", "rst", "ack")} | {"psh": ["fwd_PSH_flag_count", "bwd_PSH_flag_count"]}
    columns = ["originh", "flow_duration", "fwd_pkts_tot", "bwd_pkts_tot", "fwd_header_size_tot", "bwd_header_size_tot", "flow_iat.tot",
               *sizes.values(), *gaps.values(), *(c for v in flags.values() for c in v)]
    c = pd.concat(h.chunks(ROOT / "Data_sets/HIKARI-2021/ALLFLOWMETER_HIKARI2021.csv.zip", columns)).loc[table.uid.to_numpy()]
    packets = packet_counts(c.fwd_pkts_tot, c.bwd_pkts_tot)
    assert (packets["fwd"] == table.fwd_packets.to_numpy()).all() and (packets["bwd"] == table.bwd_packets.to_numpy()).all()
    use = c.flow_duration.to_numpy() > 0.01
    ratio = float(np.median(c["flow_iat.tot"].to_numpy()[use] / c.flow_duration.to_numpy()[use]))  # 1e6: gaps in microseconds, duration in seconds
    assert 0.9e6 < ratio < 1.1e6, ratio
    head = dict(fwd=c.fwd_header_size_tot.to_numpy(float), bwd=c.bwd_header_size_tot.to_numpy(float))
    added = from_payload(c.reset_index(drop=True), sizes, gaps, flags, head, packets, table.is_udp.to_numpy() == 1)
    v6 = c.originh.astype(str).str.contains(":").to_numpy()
    for s in ("fwd", "bwd"):
        for k in ("min", "max"):
            added[f"{s}_size_{k}"] += np.where(v6 & (packets[s] > 0), 20, 0)  # IPv6 header is 40 bytes
    y = h.labels(ROOT / "Data_sets/HIKARI-2021/ALLFLOWMETER_HIKARI2021.csv.zip", table.uid.to_numpy())
    save("hikari", added, dict(x=features(table[base.PRIMITIVES].to_numpy(float)), y=y, group=table.group.to_numpy(np.uint64)),
         dict(gap_total_over_duration=ratio, ipv6_share=float(v6.mean())))


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "research/g1_g8_c2"))
    {"agree": agree, "cic": cic, "unsw": unsw, "hikari": hikari}[sys.argv[1]]()

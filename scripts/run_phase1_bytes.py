"""Gap 8: do CSV byte columns mean the same thing as bytes measured from the captures?

    python scripts/run_phase1_bytes.py --cic tuesday_workinghours   # one process per day
    python scripts/run_phase1_bytes.py --unsw
    python scripts/run_phase1_bytes.py --ton
    python scripts/run_phase1_bytes.py --summarize
Labels are never read.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.ip_bytes import agreement, cic_ip_bytes, ton_ip_bytes, unsw_ip_bytes  # noqa: E402

OUT = ROOT / "results/phase1_open_gaps/bytes"
DATA = ROOT / "Data_sets"
CIC = ROOT / "results/uniform_resolution/extracted/cic"
V9 = ROOT / "results/final_gap_resolution_v9"
FLOW = ["flow_id", "protocol", "src2dst_packets", "dst2src_packets", "src2dst_bytes", "dst2src_bytes"]
META = ["flow_id", "src_ip", "src_port", "dst_ip", "dst_port"]


def rules():
    return yaml.safe_load((ROOT / "configs/phase1_open_gaps.yaml").read_text(encoding="utf-8"))["bytes"]


def endpoint(ip, port):
    return ip.astype(str).str.strip() + ":" + port.astype(int).astype(str)


def capture_flows(features, meta, times=False):
    from scripts.v9_mapping import keys
    f = pd.read_parquet(features, columns=FLOW + (["first_seen_ms"] if times else []))
    m = pd.read_parquet(meta, columns=META + (["bidirectional_last_seen_ms"] if times else []))
    assert f.flow_id.equals(m.flow_id)
    f["key"] = keys(m.src_ip, m.src_port, m.dst_ip, m.dst_port, f.protocol)
    f["origin"] = endpoint(m.src_ip, m.src_port)
    if times:
        f["start"], f["end"] = f.first_seen_ms // 1000, m.bidirectional_last_seen_ms // 1000
    return f


def compare(dataset, unit, joined, convert, raw):
    """Orient the capture to the CSV direction, keep equal packet counts, then test each column."""
    cfg, rows = rules(), []
    same = joined.origin.eq(joined.csv_origin).to_numpy()
    for side, a, b in (("fwd", "src2dst", "dst2src"), ("bwd", "dst2src", "src2dst")):
        packets = np.where(same, joined[a + "_packets"], joined[b + "_packets"])
        measured = np.where(same, joined[a + "_bytes"], joined[b + "_bytes"])
        equal = (packets == joined[side + "_packets"].to_numpy(float)) & (packets > 0)
        for number, protocol in ((6, "tcp"), (17, "udp")):
            pick = equal & (joined.protocol == number).to_numpy()
            part = joined[pick]
            for column, values in (("converted", convert(part, side)), ("raw_column", raw(part, side))):
                rows.append(dict(dataset=dataset, unit=unit, protocol=protocol, direction=side, column=column,
                                 joined_flows=len(joined),
                                 **agreement(values, measured[pick], packets[pick], cfg["padding_bytes_per_packet"],
                                             cfg["required_share"], cfg["minimum_flows"])))
    return rows


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / f"{name}.csv", index=False)
    print(frame.drop(columns=["joined_flows"]).round(4).to_string(index=False), flush=True)


def cic(day):
    from scripts.v9_mapping import keys
    from src.data.uniform_ground_truth import CIC_DAY_CSV_MAP
    f = capture_flows(CIC / f"{day}_features.parquet", CIC / f"{day}_meta.parquet")
    names = {"Source IP": "si", "Source Port": "sp", "Destination IP": "di", "Destination Port": "dp",
             "Protocol": "proto", "Total Fwd Packets": "fwd_packets", "Total Backward Packets": "bwd_packets",
             "Total Length of Fwd Packets": "fwd_payload", "Total Length of Bwd Packets": "bwd_payload",
             "Fwd Header Length": "fwd_header", "Bwd Header Length": "bwd_header"}
    parts = []
    with zipfile.ZipFile(DATA / "GeneratedLabelledFlows.zip") as z:
        for token in CIC_DAY_CSV_MAP[day]:
            (member,) = [n for n in z.namelist() if n.endswith(token)]
            with z.open(member) as stream:
                a = pd.read_csv(stream, encoding="latin1", usecols=lambda c: c.strip() in names, low_memory=False)
            a.columns = [names[c.strip()] for c in a.columns]
            a = a.dropna(subset=["si", "di", "proto"])
            a["key"] = keys(a.si, a.sp, a.di, a.dp, a.proto)
            a["csv_origin"] = endpoint(a.si, a.sp)
            parts.append(a.drop(columns=["si", "sp", "di", "dp"]))
    a = pd.concat(parts, ignore_index=True)
    joined = f[~f.key.duplicated(False)].merge(a[~a.key.duplicated(False)], on="key", validate="one_to_one")
    write(f"cic_{day}", compare(
        "cic", day, joined,
        lambda d, s: cic_ip_bytes(d[s + "_payload"], d[s + "_packets"], d[s + "_header"], d.protocol),
        lambda d, s: d[s + "_payload"].to_numpy(float)))


def unsw():
    from scripts.v9_mapping import keys
    captures = [json.loads(p.read_text()) for p in sorted((V9 / "unsw").glob("*manifest.json"))]
    flows = {c["capture_id"]: capture_flows(c["features_parquet"], c["meta_parquet"], times=True) for c in captures}
    low, high = min(f.start.min() for f in flows.values()), max(f.start.max() for f in flows.values())
    members, parts = json.loads((V9 / "unsw_members.json").read_text()), []
    columns = {0: "si", 1: "sp", 2: "di", 3: "dp", 4: "proto", 7: "fwd_total", 8: "bwd_total",
               16: "fwd_packets", 17: "bwd_packets", 28: "start", 29: "end"}
    with (DATA / "UNSW-NB15.zip").open("rb") as archive:
        for i in range(1, 5):
            (m,) = [x for x in members if x["verified"] and x["member"].endswith(f"/UNSW-NB15_{i}.csv")]
            archive.seek(m["offset"])
            for a in pd.read_csv(io.BytesIO(archive.read(m["bytes"])), header=None, usecols=list(columns),
                                 dtype=str, chunksize=100000, encoding="utf-8-sig"):
                a = a.rename(columns=columns)
                a = a[a.proto.isin(["tcp", "udp"]) & a.sp.str.fullmatch("[0-9]+", na=False)
                      & a.dp.str.fullmatch("[0-9]+", na=False)]
                a = a[a.start.astype(int).between(low, high)]
                if len(a):
                    parts.append(a)
    a = pd.concat(parts, ignore_index=True)
    a["key"] = keys(a.si, a.sp, a.di, a.dp, a.proto.map({"tcp": 6, "udp": 17}))
    a["csv_origin"] = endpoint(a.si, a.sp)
    numeric = ["fwd_total", "bwd_total", "fwd_packets", "bwd_packets", "start", "end"]
    a[numeric] = a[numeric].astype(int)
    join, rows = ["key", "start", "end"], []
    a = a[~a.duplicated(join, keep=False)]
    for name, f in flows.items():
        joined = f[~f.duplicated(join, keep=False)].merge(a, on=join, validate="one_to_one")
        rows += compare("unsw", name, joined, lambda d, s: unsw_ip_bytes(d[s + "_total"], d.protocol),
                        lambda d, s: d[s + "_total"].to_numpy(float))
    write("unsw", rows)


def ton():
    """No ToN-IoT capture exists locally. Compare Zeek with nProbe records of the same traffic instead."""
    from scripts.v9_mapping import keys
    use = {"FLOW_START_MILLISECONDS": "ms", "IPV4_SRC_ADDR": "si", "L4_SRC_PORT": "sp", "IPV4_DST_ADDR": "di",
           "L4_DST_PORT": "dp", "PROTOCOL": "protocol", "IN_BYTES": "src2dst_bytes", "IN_PKTS": "src2dst_packets",
           "OUT_BYTES": "dst2src_bytes", "OUT_PKTS": "dst2src_packets"}
    with zipfile.ZipFile(DATA / "NF-ToN-IoT-v3.zip") as z:
        (member,) = [n for n in z.namelist() if n.endswith("NF-ToN-IoT-v3.csv")]
        parts = []
        with z.open(member) as stream:
            for f in pd.read_csv(stream, usecols=list(use), nrows=rules()["ton_netflow_rows"], chunksize=250000):
                f = f.rename(columns=use)
                f = f[f.protocol.isin([6, 17])]
                f["key"] = keys(f.si, f.sp, f.di, f.dp, f.protocol)
                f["origin"] = endpoint(f.si, f.sp)
                parts.append(f.drop(columns=["si", "sp", "di", "dp"]))
    f = pd.concat(parts, ignore_index=True)
    low, high = f.ms.min() / 1000 - 2, f.ms.max() / 1000 + 2
    names = {"ts": "ts", "src_ip": "si", "src_port": "sp", "dst_ip": "di", "dst_port": "dp", "proto": "proto",
             "src_bytes": "fwd_payload", "dst_bytes": "bwd_payload", "src_pkts": "fwd_packets",
             "dst_pkts": "bwd_packets", "src_ip_bytes": "fwd_ip", "dst_ip_bytes": "bwd_ip"}
    parts = []
    with zipfile.ZipFile(DATA / "ToN-IoT-Processed-Network.zip") as z:
        files = [n for n in z.namelist() if n.endswith(".csv")]
        first = {n: pd.read_csv(z.open(n), usecols=[0], nrows=1).iloc[0, 0] for n in files}
        order = sorted(files, key=first.get)
        for i, name in enumerate(order):
            end = first[order[i + 1]] if i + 1 < len(order) else np.inf
            if first[name] > high or end < low:
                continue
            a = pd.read_csv(z.open(name), usecols=lambda c: c.strip("\ufeff") in names, low_memory=False,
                            encoding="utf-8-sig").rename(columns=names)
            a = a[a.proto.isin(["tcp", "udp"]) & a.ts.between(low, high)]
            for c in ("fwd_payload", "bwd_payload"):
                a[c] = pd.to_numeric(a[c], errors="coerce")
            a["key"] = keys(a.si, a.sp, a.di, a.dp, a.proto.map({"tcp": 6, "udp": 17}))
            a["csv_origin"] = endpoint(a.si, a.sp)
            parts.append(a.drop(columns=["si", "sp", "di", "dp"]))
    a = pd.concat(parts, ignore_index=True)
    joined = f[~f.key.duplicated(False)].merge(a[~a.key.duplicated(False)], on="key", validate="one_to_one")
    joined = joined[(joined.ms / 1000 - joined.ts).abs() <= 2]
    write("ton", compare("ton", "nprobe_cross_check", joined, lambda d, s: ton_ip_bytes(d[s + "_ip"], d.protocol),
                         lambda d, s: d[s + "_payload"].to_numpy(float)))


def summarize():
    cfg = rules()
    frame = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("*.csv")) if p.stem != "all"], ignore_index=True)
    explored = set(cfg["exploration"]["cic"]) | set(cfg["exploration"]["unsw"])
    frame["set"] = np.where(frame.unit.isin(explored), "exploration", "confirmation")
    frame.to_csv(OUT / "all.csv", index=False)
    check = frame[frame.set == "confirmation"]
    if set(check[check.dataset == "cic"].unit) != {f"{d}_workinghours" for d in ("tuesday", "wednesday", "thursday", "friday")} \
            or check[check.dataset == "unsw"].unit.nunique() != 7 or "ton" not in set(check.dataset):
        raise ValueError("Confirmation set is incomplete")
    verdicts = {}
    for (dataset, protocol, column), part in check.groupby(["dataset", "protocol", "column"]):
        found = set(part.verdict) - {"TOO_FEW_FLOWS"}
        worst = next((v for v in ("NOT_VERIFIED", "BOUNDED", "EXACT") if v in found), "TOO_FEW_FLOWS")
        verdicts.setdefault(dataset, {}).setdefault(column, {})[protocol] = dict(
            verdict=worst, flows=int(part.flows.sum()),
            minimum_exact_share=float(part.exact_share.min()), minimum_bounded_share=float(part.bounded_share.min()),
            median_ratio_range=[float(part.median_ratio.min()), float(part.median_ratio.max())])
    (OUT / "verdict.json").write_text(json.dumps(dict(
        unit=cfg["target_unit"], evidence=dict(cic="capture", unsw="capture", ton="second exporter, no capture"),
        confirmation=verdicts), indent=2), encoding="utf-8")
    print(json.dumps(verdicts, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cic", choices=[f"{d}_workinghours" for d in ("monday", "tuesday", "wednesday", "thursday", "friday")])
    for flag in ("--unsw", "--ton", "--summarize"):
        parser.add_argument(flag, action="store_true")
    a = parser.parse_args()
    if a.cic:
        cic(a.cic)
    elif a.unsw:
        unsw()
    elif a.ton:
        ton()
    elif a.summarize:
        summarize()
    else:
        parser.error("Choose --cic DAY, --unsw, --ton or --summarize")

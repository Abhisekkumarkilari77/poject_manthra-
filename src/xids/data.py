"""Two dataset adapters (CIC-IDS2017, UNSW-NB15) that produce one flow table each."""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data.ip_bytes import cic_ip_bytes, unsw_ip_bytes

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/xids"
POOL = OUT / "data"
PRIMITIVES = ["duration_s", "fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes", "is_udp"]


def config() -> dict:
    return yaml.safe_load((ROOT / "configs/xids.yaml").read_text(encoding="utf-8"))


def cic_family(label: str) -> str:
    text = label.lower()
    for key, name in (("benign", "Normal"), ("ddos", "DDoS"), ("dos", "DoS"), ("patator", "BruteForce"),
                      ("web", "WebAttack"), ("portscan", "PortScan"), ("bot", "Bot"), ("infil", "Infiltration"),
                      ("heartbleed", "Heartbleed")):
        if key in text:
            return name
    raise ValueError(f"Unknown CIC label: {label!r}")


def cic_time(text: pd.Series) -> pd.Series:
    """The files use a 12-hour clock without AM/PM. Captures ran in working hours, so 1-7 means afternoon."""
    time = pd.to_datetime(text.str.strip(), format="mixed", dayfirst=True)
    return time + pd.to_timedelta(np.where(time.dt.hour < 8, 12, 0), unit="h")


def read_cic() -> tuple[pd.DataFrame, dict]:
    names = {"Timestamp": "time", "Protocol": "protocol", "Flow Duration": "duration_s", "Total Fwd Packets": "fwd_packets",
             "Total Backward Packets": "bwd_packets", "Total Length of Fwd Packets": "fp", "Total Length of Bwd Packets": "bp",
             "Fwd Header Length": "fh", "Bwd Header Length": "bh", "Label": "label"}
    parts, audit = [], {}
    with zipfile.ZipFile(ROOT / "Data_sets/GeneratedLabelledFlows.zip") as z:
        for member in [n for n in z.namelist() if n.endswith(".csv")]:
            d = pd.read_csv(z.open(member), encoding="latin1", low_memory=False, usecols=lambda c: c.strip() in names)
            d.columns = [names[c.strip()] for c in d.columns]
            audit["blank_rows"] = audit.get("blank_rows", 0) + int(d.label.isna().sum())
            d = d.dropna(subset=["label"])
            d["time"] = cic_time(d.time)
            parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d["duration_s"] *= 1e-6
    d["family"] = d.label.map({v: cic_family(v) for v in d.label.unique()})
    for side, payload, header in (("fwd", "fp", "fh"), ("bwd", "bp", "bh")):
        d[side + "_bytes"] = cic_ip_bytes(d[payload], d[side + "_packets"], d[header], d.protocol)
    return d, audit


def read_unsw() -> tuple[pd.DataFrame, dict]:
    columns = {4: "proto", 6: "duration_s", 7: "fwd_bytes", 8: "bwd_bytes", 16: "fwd_packets", 17: "bwd_packets",
               28: "time", 47: "family", 48: "y"}
    members = json.loads((ROOT / "results/final_gap_resolution_v9/unsw_members.json").read_text())
    parts = []
    with (ROOT / "Data_sets/UNSW-NB15.zip").open("rb") as f:  # truncated archive: verified members are read by offset
        for i in range(1, 5):
            (m,) = [x for x in members if x["verified"] and x["member"].endswith(f"/UNSW-NB15_{i}.csv")]
            f.seek(m["offset"])
            parts.append(pd.read_csv(io.BytesIO(f.read(m["bytes"])), header=None, usecols=list(columns),
                                     encoding="utf-8-sig", low_memory=False).rename(columns=columns))
    d = pd.concat(parts, ignore_index=True)
    d["time"] = pd.to_datetime(d.time, unit="s")
    d["family"] = np.where(d.y == 1, d.family.astype(str).str.strip().replace("Backdoors", "Backdoor"), "Normal")
    d["protocol"] = d.proto.str.lower().map({"tcp": 6, "udp": 17}).fillna(0).astype(int)
    for side in ("fwd", "bwd"):
        d[side + "_bytes"] = unsw_ip_bytes(d[side + "_bytes"], d.protocol)
    return d, {}


def build(name: str) -> dict:
    """Validate one dataset, remove excess duplicates and store features apart from labels."""
    cfg = config()["population"]
    d, audit = {"cic": read_cic, "unsw": read_unsw}[name]()
    audit.update(dataset=name, rows=len(d), attacks=int((d.family != "Normal").sum()))
    keep = d.protocol.isin([6, 17])
    audit.update(other_protocol_rows=int((~keep).sum()), other_protocol_attacks=int(((d.family != "Normal") & ~keep).sum()))
    d = d[keep]
    d["is_udp"] = (d.protocol == 17).astype(int)
    for side in ("fwd", "bwd"):  # bytes of absent directions are 0; padding differences are floored away
        d[side + "_bytes"] = np.where(d[side + "_packets"] > 0,
                                      np.maximum(d[side + "_bytes"], cfg["minimum_packet_size"] * d[side + "_packets"]), 0)
    values = d[PRIMITIVES].to_numpy(float)
    valid = np.isfinite(values).all(1) & (values >= 0).all(1) & (values[:, 1] + values[:, 2] > 0) & d.time.notna().to_numpy()
    audit["invalid_or_missing_rows"] = int((~valid).sum())
    d = d[valid].reset_index(drop=True)
    d["group"] = pd.util.hash_pandas_object(d[PRIMITIVES].round(6), index=False).to_numpy()
    y = d.family.ne("Normal")
    label_rate = y.groupby(d.group).transform("mean")
    audit.update(duplicate_rows=int(d.group.duplicated().sum()), signatures=int(d.group.nunique()),
                 rows_with_conflicting_labels=int(((label_rate > 0) & (label_rate < 1)).sum()))
    order = np.random.default_rng(0).permutation(len(d))
    rank = d.iloc[order].groupby("group").cumcount().reindex(d.index)
    d = d[rank < cfg["maximum_flows_per_signature"]].sort_values("time", kind="stable").reset_index(drop=True)
    audit.update(kept_rows=len(d), kept_attacks=int(d.family.ne("Normal").sum()), first=str(d.time.min()), last=str(d.time.max()),
                 families=d.family.value_counts().to_dict(), udp_attack_share=float(d.family[d.is_udp == 1].ne("Normal").mean()),
                 tcp_attack_share=float(d.family[d.is_udp == 0].ne("Normal").mean()))
    POOL.mkdir(parents=True, exist_ok=True)
    d[PRIMITIVES + ["time", "group"]].to_parquet(POOL / f"{name}.parquet", index=False)
    d[["family"]].to_parquet(POOL / f"{name}_family.parquet", index=False)
    np.save(POOL / f"{name}_y.npy", d.family.ne("Normal").to_numpy(np.int8))
    (POOL / f"{name}_audit.json").write_text(json.dumps(audit, indent=1), encoding="utf-8")
    return audit


def partitions(name: str, seed: int) -> dict[str, np.ndarray]:
    """Row positions per partition. Whole signature groups, chosen without labels."""
    cfg = config()
    group = pd.read_parquet(POOL / f"{name}.parquet", columns=["group"]).group.to_numpy(np.uint64)
    bucket = pd.util.hash_array(group ^ np.uint64(seed * 1000003)) % 10
    out, start = {}, 0
    for offset, (part, tenths) in enumerate(cfg["split"].items()):
        rows = np.flatnonzero((bucket >= start) & (bucket < start + tenths))
        start += tenths
        size = min(len(rows), cfg["rows"][part])
        out[part] = np.sort(np.random.default_rng([seed, offset]).choice(rows, size, replace=False))
    return out


def flows(name: str) -> np.ndarray:
    return pd.read_parquet(POOL / f"{name}.parquet", columns=PRIMITIVES).to_numpy(float)


def folds(name: str, rows: np.ndarray) -> np.ndarray:
    """Source environments: attack families in 3 groups by frequency, normal traffic in 3 time blocks."""
    family = pd.read_parquet(POOL / f"{name}_family.parquet").family.iloc[rows].to_numpy()
    out = np.empty(len(rows), int)
    attack = family != "Normal"
    order = pd.Series(family[attack]).value_counts().index
    out[attack] = pd.Series(family[attack]).map({f: i % 3 for i, f in enumerate(order)})
    out[~attack] = np.arange((~attack).sum()) * 3 // max(1, (~attack).sum())  # rows are in time order
    return out

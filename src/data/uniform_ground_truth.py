"""Phase 2 (Gate B): Deterministic bidirectional 5-tuple ground-truth mapping for CIC-IDS2017 NFStream flows."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

CIC_DAY_CSV_MAP = {
    "monday_workinghours": ["Monday-WorkingHours.pcap_ISCX.csv"],
    "tuesday_workinghours": ["Tuesday-WorkingHours.pcap_ISCX.csv"],
    "wednesday_workinghours": ["Wednesday-workingHours.pcap_ISCX.csv"],
    "thursday_workinghours": [
        "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
        "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    ],
    "friday_workinghours": [
        "Friday-WorkingHours-Morning.pcap_ISCX.csv",
        "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
        "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    ],
}


def _canonical_5tuple_keys(
    src_ip: pd.Series,
    src_port: pd.Series,
    dst_ip: pd.Series,
    dst_port: pd.Series,
    proto: pd.Series,
) -> pd.Series:
    s_ep = src_ip.astype(str).str.strip() + ":" + src_port.fillna(0).astype(int).astype(str)
    d_ep = dst_ip.astype(str).str.strip() + ":" + dst_port.fillna(0).astype(int).astype(str)
    lo = np.where(s_ep <= d_ep, s_ep, d_ep)
    hi = np.where(s_ep <= d_ep, d_ep, s_ep)
    return pd.Series(lo + "|" + hi + "|" + proto.fillna(0).astype(int).astype(str), index=src_ip.index)


def map_cic_day(
    capture_id: str,
    feat_parquet: Path,
    meta_parquet: Path,
    labelled_zip: Path,
    out_parquet: Path,
) -> dict:
    """Map one CIC-IDS2017 NFStream capture to original GeneratedLabelledFlows labels."""
    df_feat = pd.read_parquet(feat_parquet)
    df_meta = pd.read_parquet(meta_parquet)
    assert len(df_feat) == len(df_meta)

    csv_tokens = CIC_DAY_CSV_MAP[capture_id]
    ann_parts = []
    with zipfile.ZipFile(labelled_zip) as zf:
        members = zf.namelist()
        for tok in csv_tokens:
            matches = [m for m in members if tok in m]
            if not matches:
                raise FileNotFoundError(f"Missing {tok} in {labelled_zip}")
            with zf.open(matches[0]) as fh:
                try:
                    part = pd.read_csv(
                        fh,
                        usecols=lambda c: c.strip() in {"Source IP", "Source Port", "Destination IP", "Destination Port", "Protocol", "Label"},
                        encoding="utf-8",
                        low_memory=False,
                    )
                except UnicodeDecodeError:
                    with zf.open(matches[0]) as fh2:
                        part = pd.read_csv(
                            fh2,
                            usecols=lambda c: c.strip() in {"Source IP", "Source Port", "Destination IP", "Destination Port", "Protocol", "Label"},
                            encoding="latin1",
                            low_memory=False,
                        )
            part.columns = [c.strip() for c in part.columns]
            part = part.dropna(subset=["Source IP", "Destination IP", "Protocol", "Label"])
            ann_parts.append(part)

    ann = pd.concat(ann_parts, ignore_index=True)
    ann["y"] = (ann["Label"].astype(str).str.strip().str.upper() != "BENIGN").astype(np.int8)
    ann["key"] = _canonical_5tuple_keys(
        ann["Source IP"], ann["Source Port"], ann["Destination IP"], ann["Destination Port"], ann["Protocol"]
    )

    # Aggregate annotation keys: keep only unambiguous keys (all annotations agree on 0 or 1)
    grp = ann.groupby("key")["y"].agg(["min", "max", "count"])
    unambig = grp[grp["min"] == grp["max"]][["min"]].rename(columns={"min": "label"})
    n_ambiguous_keys = int((grp["min"] != grp["max"]).sum())

    flow_keys = _canonical_5tuple_keys(
        df_meta["src_ip"], df_meta["src_port"], df_meta["dst_ip"], df_meta["dst_port"], df_feat["protocol"]
    )
    mapped = pd.DataFrame({"flow_id": df_feat["flow_id"], "key": flow_keys}).merge(
        unambig, left_on="key", right_index=True, how="left"
    )

    valid_mask = mapped["label"].isin([0, 1]).to_numpy()
    n_total = int(len(df_feat))
    n_matched = int(valid_mask.sum())
    n_excluded = n_total - n_matched

    df_out = df_feat.loc[valid_mask].copy().reset_index(drop=True)
    df_out["label"] = mapped.loc[valid_mask, "label"].astype(np.int8).to_numpy()
    df_out["capture_id"] = capture_id
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_parquet(out_parquet, index=False)

    return {
        "capture_id": capture_id,
        "n_extracted": n_total,
        "n_matched_unambiguous": n_matched,
        "n_excluded_unmatched_or_ambiguous": n_excluded,
        "coverage_pct": round(100.0 * n_matched / max(1, n_total), 2),
        "n_ambiguous_5tuple_keys": n_ambiguous_keys,
        "n_benign": int((df_out["label"] == 0).sum()),
        "n_attack": int((df_out["label"] == 1).sum()),
        "out_parquet": str(out_parquet),
    }

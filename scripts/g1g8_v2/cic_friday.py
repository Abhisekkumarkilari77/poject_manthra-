"""usage: cic_friday.py flows | match   Rules: configs/g1g8_v2/cic_friday.json."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from xids2.cic_labels import event_windows  # noqa: E402
from xids2.label_match import match_events  # noqa: E402

PCAP = ROOT / "Data_sets/raw_v2/cic_download/Friday-WorkingHours.pcap"
FLOWS = ROOT / "Data_sets/raw_v2/flows/cic_friday.parquet"
COLUMNS = {"Source IP": "src_ip", "Source Port": "src_port", "Destination IP": "dst_ip", "Destination Port": "dst_port",
           "Protocol": "protocol", "Timestamp": "timestamp", "Flow Duration": "duration", "Label": "category"}


def flows(cfg):
    import nfstream

    assert PCAP.stat().st_size == cfg["source"]["bytes"]
    h = hashlib.sha256()
    with PCAP.open("rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    assert h.hexdigest() == cfg["source"]["sha256"], "hash mismatch"
    opts = {k: v for k, v in cfg["extractor"].items() if k != "tool"}
    d = nfstream.NFStreamer(source=str(PCAP), **opts).to_pandas()
    d.to_parquet(FLOWS.with_suffix(".tmp"))
    FLOWS.with_suffix(".tmp").replace(FLOWS)
    print(len(d), "flows")


def read_events(cfg):
    z = zipfile.ZipFile(ROOT / "Data_sets/GeneratedLabelledFlows.zip")
    parts = []
    for name in z.namelist():
        if "Friday" in name:
            d = pd.read_csv(z.open(name), encoding="latin-1", skipinitialspace=True, low_memory=False)
            d.columns = d.columns.str.strip()
            parts.append(d[list(COLUMNS)].dropna().rename(columns=COLUMNS))
    d = pd.concat(parts, ignore_index=True)
    d = d[d.protocol.isin(cfg["protocols"])].drop_duplicates().reset_index(drop=True)
    d["start"], d["end"] = event_windows(d.timestamp, d.duration, cfg["csv_time"]["utc_offset_hours"])
    return d


def match(cfg):
    tol = cfg["time_tolerance_seconds"]
    f = pd.read_parquet(FLOWS, columns=["protocol", "src_ip", "src_port", "dst_ip", "dst_port",
                                        "bidirectional_first_seen_ms", "bidirectional_last_seen_ms"])
    f["start"] = f.pop("bidirectional_first_seen_ms") / 1000
    f["end"] = f.pop("bidirectional_last_seen_ms") / 1000
    lo, hi = float(f.start.min()), float(f.end.max())
    f = f[f.protocol.isin(cfg["protocols"])].reset_index(drop=True)
    events = read_events(cfg)
    events = events[(events.start <= hi + tol) & (events.end >= lo - tol)].reset_index(drop=True)
    attack = events[events.category != "BENIGN"].reset_index(drop=True)
    hit, attack_categories = match_events(f, attack, tol)
    _, all_categories = match_events(f, events, tol)
    matched = attack_categories > 0
    share = float(hit.mean())
    conflict = float((all_categories[matched] > 1).mean()) if matched.any() else 1.0
    placebo = {s: float(match_events(f, attack.assign(start=attack.start + s, end=attack.end + s), tol)[0].mean())
               for s in (-3600, -600, 600, 3600)}
    by = pd.DataFrame({"category": attack.category, "hit": hit}).groupby("category").hit
    out = {
        "capture_span_utc": [str(pd.to_datetime(lo, unit="s")), str(pd.to_datetime(hi, unit="s"))],
        "tcp_udp_flows": len(f), "attack_flows": int(matched.sum()), "attack_events": len(attack),
        "matched_event_share": share, "conflicting_flow_share": conflict,
        "by_category": {k: {"events": int(v.size), "matched_share": float(v.mean())} for k, v in by},
        "placebo_matched_share_when_events_are_moved_by_seconds": placebo,
        "gate_matched_passed": share >= cfg["gate"]["matched_event_share_min"],
        "gate_conflict_passed": conflict < cfg["gate"]["conflicting_flow_share_max"],
    }
    out["gate_passed"] = out["gate_matched_passed"] and out["gate_conflict_passed"]
    (ROOT / "results/g1g8_v2/cic_friday_result.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    np.save(ROOT / "Data_sets/raw_v2/cic_friday_attack_flows.npy", matched)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"flows": flows, "match": match}[sys.argv[1]](json.loads((ROOT / "configs/g1g8_v2/cic_friday.json").read_text()))

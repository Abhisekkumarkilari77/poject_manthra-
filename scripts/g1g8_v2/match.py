"""Label the rebuilt UNSW flows from the ground-truth list and apply the gate fixed in configs/g1g8_v2/pilot.json."""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from xids2.label_match import match_events  # noqa: E402

GT = {"Start time": "start", "Last time": "end", "Attack category": "category", "Protocol": "protocol",
      "Source IP": "src_ip", "Source Port": "src_port", "Destination IP": "dst_ip", "Destination Port": "dst_port"}


def read_events(cfg):
    members = json.loads((ROOT / "results/final_gap_resolution_v9/unsw_members.json").read_text())
    (m,) = [x for x in members if x["member"].endswith("/NUSW-NB15_GT.csv")]
    with (ROOT / "Data_sets/UNSW-NB15.zip").open("rb") as f:
        f.seek(m["offset"])
        d = pd.read_csv(io.BytesIO(f.read(m["bytes"])), usecols=list(GT), encoding="utf-8-sig", low_memory=False)
    d = d.rename(columns=GT).dropna()
    d["protocol"] = d.protocol.astype(str).str.strip().str.lower().map(cfg["protocols"])
    d = d.dropna(subset=["protocol"])
    d["protocol"] = d.protocol.astype(int)
    d["category"] = d.category.astype(str).str.strip().replace("Backdoors", "Backdoor")
    for c in ("src_ip", "dst_ip"):
        d[c] = d[c].astype(str).str.strip()
    return d.drop_duplicates().reset_index(drop=True)


def main():
    cfg = json.loads((ROOT / "configs/g1g8_v2/pilot.json").read_text())
    tol = cfg["time_tolerance_seconds"]
    parts, spans = [], {}
    for n in cfg["captures"]:
        d = pd.read_parquet(ROOT / f"Data_sets/raw_v2/flows/{n}.parquet",
                            columns=["protocol", "src_ip", "src_port", "dst_ip", "dst_port",
                                     "bidirectional_first_seen_ms", "bidirectional_last_seen_ms"])
        d["start"] = d.pop("bidirectional_first_seen_ms") / 1000
        d["end"] = d.pop("bidirectional_last_seen_ms") / 1000
        spans[n] = (float(d.start.min()), float(d.end.max()))
        parts.append(d[d.protocol.isin(cfg["protocols"].values())])
    flows = pd.concat(parts, ignore_index=True)
    events = read_events(cfg)
    # the folder is named 17-2-2015, but the packets are dated 18 February UTC: take the dates from the packets
    dates = {pd.to_datetime(t, unit="s").date() for span in spans.values() for t in span}
    on_day = pd.to_datetime(events.start, unit="s").dt.date.isin(dates).to_numpy()
    covered = np.zeros(len(events), dtype=bool)
    for lo, hi in spans.values():
        covered |= ((events.start <= hi + tol) & (events.end >= lo - tol)).to_numpy()
    hit, categories = match_events(flows, events, tol)
    matched = categories > 0
    share = float(hit[covered].mean()) if covered.any() else 0.0
    conflict = float((categories[matched] > 1).mean()) if matched.any() else 1.0
    by_category = pd.DataFrame({"category": events.category[covered], "hit": hit[covered]}).groupby("category").hit
    out = {
        "capture_spans_utc": {n: [str(pd.to_datetime(a, unit="s")), str(pd.to_datetime(b, unit="s"))]
                              for n, (a, b) in spans.items()},
        "tcp_udp_flows": len(flows), "attack_flows": int(matched.sum()),
        "events_in_capture_time": int(covered.sum()), "matched_event_share": share,
        "utc_dates_of_packets": sorted(map(str, dates)), "events_on_those_dates": int(on_day.sum()),
        "matched_event_share_whole_date": float(hit[on_day].mean()),
        "conflicting_flow_share": conflict,
        "by_category": {k: {"events": int(v.size), "matched_share": float(v.mean())} for k, v in by_category},
        "gate_matched_passed": share >= cfg["gate"]["matched_event_share_min"],
        "gate_conflict_passed": conflict < cfg["gate"]["conflicting_flow_share_max"],
    }
    out["gate_passed"] = out["gate_matched_passed"] and out["gate_conflict_passed"]
    (ROOT / "results/g1g8_v2/pilot_result.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    np.save(ROOT / "Data_sets/raw_v2/flow_attack_categories.npy", categories)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

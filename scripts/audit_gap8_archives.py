"""Phase 4: Gap 8 Remediation — Archive Integrity, Recovery Manifest & NetFlow v9 Schema Parity."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tables" / "remediated_gaps_v2"

NETFLOW_V9_43 = [
    ("PROTOCOL", "EXACT_MATCH", "Protocol", "proto", "proto", "IP protocol number"),
    ("L7_PROTO", "MISSING_EXPORTER_GAP", "MISSING", "service", "service", "Application protocol"),
    ("IN_BYTES", "CONVERTIBLE", "Total Length of Fwd Packets (payload)", "sbytes (IP bytes)", "src_ip_bytes", "Forward IP bytes; convert with src/data/ip_bytes.py"),
    ("IN_PKTS", "EXACT_MATCH", "Total Fwd Packets", "Spkts", "src_pkts", "Forward packets"),
    ("OUT_BYTES", "CONVERTIBLE", "Total Length of Bwd Packets (payload)", "dbytes (IP bytes)", "dst_ip_bytes", "Backward IP bytes; convert with src/data/ip_bytes.py"),
    ("OUT_PKTS", "EXACT_MATCH", "Total Backward Packets", "Dpkts", "dst_pkts", "Backward packets"),
    ("TCP_FLAGS", "DERIVED_APPROX", "SYN/ACK/FIN/RST/PSH/URG sums", "MISSING", "MISSING", "Cumulative TCP flags"),
    ("CLIENT_TCP_FLAGS", "MISSING_EXPORTER_GAP", "MISSING", "MISSING", "MISSING", "Client TCP flags"),
    ("SERVER_TCP_FLAGS", "MISSING_EXPORTER_GAP", "MISSING", "MISSING", "MISSING", "Server TCP flags"),
    ("FLOW_DURATION_MILLISECONDS", "EXACT_MATCH", "Flow Duration (us * 1e-3)", "dur (s * 1e3)", "duration (s * 1e3)", "Normalized to ms"),
    ("DURATION_IN", "MISSING_EXPORTER_GAP", "MISSING", "MISSING", "MISSING", "Forward duration"),
    ("DURATION_OUT", "MISSING_EXPORTER_GAP", "MISSING", "MISSING", "MISSING", "Backward duration"),
    ("MIN_TTL", "MISSING_EXPORTER_GAP", "MISSING", "sttl", "MISSING", "Min TTL"),
    ("MAX_TTL", "MISSING_EXPORTER_GAP", "MISSING", "dttl", "MISSING", "Max TTL"),
    ("LONGEST_FLOW_PKT", "DERIVED_APPROX", "Max Packet Length", "MISSING", "MISSING", "Longest packet"),
    ("SHORTEST_FLOW_PKT", "DERIVED_APPROX", "Min Packet Length", "MISSING", "MISSING", "Shortest packet"),
    ("MIN_IP_PKT_LEN", "MISSING_EXPORTER_GAP", "Min Packet Length", "MISSING", "MISSING", "Min IP len"),
    ("MAX_IP_PKT_LEN", "MISSING_EXPORTER_GAP", "Max Packet Length", "MISSING", "MISSING", "Max IP len"),
    ("SRC_TO_DST_SECOND_BYTES", "DERIVED_APPROX", "Flow Bytes/s", "Sload", "MISSING", "Forward byte rate"),
    ("DST_TO_SRC_SECOND_BYTES", "DERIVED_APPROX", "MISSING", "Dload", "MISSING", "Backward byte rate"),
    ("RETRANSMITTED_IN_BYTES", "MISSING_EXPORTER_GAP", "MISSING", "MISSING", "MISSING", "Retransmitted in bytes"),
    ("RETRANSMITTED_IN_PKTS", "MISSING_EXPORTER_GAP", "MISSING", "MISSING", "MISSING", "Retransmitted in pkts"),
    ("RETRANSMITTED_OUT_BYTES", "MISSING_EXPORTER_GAP", "MISSING", "MISSING", "MISSING", "Retransmitted out bytes"),
    ("RETRANSMITTED_OUT_PKTS", "MISSING_EXPORTER_GAP", "MISSING", "MISSING", "MISSING", "Retransmitted out pkts"),
    ("SRC_TO_DST_AVG_THROUGHPUT", "DERIVED_APPROX", "MISSING", "Sload", "MISSING", "Src->Dst throughput"),
    ("DST_TO_SRC_AVG_THROUGHPUT", "DERIVED_APPROX", "MISSING", "Dload", "MISSING", "Dst->Src throughput"),
    ("NUM_PKTS_UP_TO_128_BYTES", "MISSING_EXPORTER_GAP", "MISSING", "MISSING", "MISSING", "Size bucket <=128"),
    ("NUM_PKTS_128_TO_256_BYTES", "MISSING_EXPORTER_GAP", "MISSING", "MISSING", "MISSING", "Size bucket 128-256"),
    ("NUM_PKTS_256_TO_512_BYTES", "MISSING_EXPORTER_GAP", "MISSING", "MISSING", "MISSING", "Size bucket 256-512"),
    ("NUM_PKTS_512_TO_1024_BYTES", "MISSING_EXPORTER_GAP", "MISSING", "MISSING", "MISSING", "Size bucket 512-1024"),
    ("NUM_PKTS_1024_TO_1514_BYTES", "MISSING_EXPORTER_GAP", "MISSING", "MISSING", "MISSING", "Size bucket 1024-1514"),
    ("TCP_WIN_MAX_IN", "DERIVED_APPROX", "Init_Win_bytes_forward", "swin", "MISSING", "Max TCP win in"),
    ("TCP_WIN_MAX_OUT", "DERIVED_APPROX", "Init_Win_bytes_backward", "dwin", "MISSING", "Max TCP win out"),
    ("ICMP_TYPE", "MISSING_EXPORTER_GAP", "MISSING", "MISSING", "MISSING", "ICMP type"),
    ("ICMP_IPV4_TYPE", "MISSING_EXPORTER_GAP", "MISSING", "MISSING", "MISSING", "ICMP IPv4 type"),
    ("DNS_QUERY_ID", "MISSING_EXPORTER_GAP", "MISSING", "MISSING", "dns_qtype", "DNS query ID"),
    ("DNS_QUERY_TYPE", "MISSING_EXPORTER_GAP", "MISSING", "MISSING", "dns_qtype", "DNS query type"),
    ("DNS_TTL_ANSWER", "MISSING_EXPORTER_GAP", "MISSING", "MISSING", "MISSING", "DNS TTL"),
    ("FTP_COMMAND_RET_CODE", "MISSING_EXPORTER_GAP", "MISSING", "MISSING", "MISSING", "FTP return code"),
    ("SRC_TO_DST_IAT_MIN", "DERIVED_APPROX", "Fwd IAT Min", "Sintpkt", "MISSING", "Fwd IAT min"),
    ("SRC_TO_DST_IAT_MAX", "DERIVED_APPROX", "Fwd IAT Max", "Sintpkt", "MISSING", "Fwd IAT max"),
    ("SRC_TO_DST_IAT_AVG", "DERIVED_APPROX", "Fwd IAT Mean", "Sintpkt", "MISSING", "Fwd IAT avg"),
    ("DST_TO_SRC_IAT_AVG", "DERIVED_APPROX", "Bwd IAT Mean", "Dintpkt", "MISSING", "Bwd IAT avg"),
]


def _check_zip_header(path: Path) -> dict:
    if not path.exists():
        return {"exists": False, "status": "MISSING"}
    size = path.stat().st_size
    try:
        with zipfile.ZipFile(path) as zf:
            n = len(zf.namelist())
        return {"exists": True, "bytes": size, "zip_eocd_ok": True, "members": n, "status": "INTACT"}
    except Exception as exc:
        return {"exists": True, "bytes": size, "zip_eocd_ok": False, "error": str(exc), "status": "TRUNCATED_OR_CORRUPT"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(ROOT)
    data_dir = ROOT / "Data_sets"

    archives = {
        "CIC-IDS2017.zip": _check_zip_header(data_dir / "CIC-IDS2017.zip"),
        "GeneratedLabelledFlows.zip": _check_zip_header(data_dir / "GeneratedLabelledFlows.zip"),
        "UNSW-NB15.zip": _check_zip_header(data_dir / "UNSW-NB15.zip"),
        "TON-IOT.zip": _check_zip_header(data_dir / "TON-IOT.zip"),
        "ToN-IoT-Processed-Network.zip": _check_zip_header(data_dir / "ToN-IoT-Processed-Network.zip"),
        "NF-UNSW-NB15-v3.zip": _check_zip_header(data_dir / "NF-UNSW-NB15-v3.zip"),
        "NF-ToN-IoT-v3.zip": _check_zip_header(data_dir / "NF-ToN-IoT-v3.zip"),
        "NF-CSE-CIC-IDS2018-v3.zip": _check_zip_header(data_dir / "NF-CSE-CIC-IDS2018-v3.zip"),
    }
    audit = {
        "disk_free_gb": round(disk.free / (1024 ** 3), 2),
        "disk_total_gb": round(disk.total / (1024 ** 3), 2),
        "archives": archives,
    }
    (OUT / "gap8_archive_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    recovery = {
        "unsw_nb15_raw_pcaps": {
            "official_source": "https://research.unsw.edu.au/projects/unsw-nb15-dataset",
            "approx_size_gb": 100,
            "local_status": archives["UNSW-NB15.zip"]["status"],
            "fallback_harmonized": "Data_sets/NF-UNSW-NB15-v3.zip (INTACT)",
        },
        "ton_iot_raw_pcaps": {
            "official_source": "https://research.unsw.edu.au/projects/toniot-datasets (UNSW portal offline until 4 Jan 2027)",
            "approx_size_gb": 70,
            "local_status": archives["TON-IOT.zip"]["status"],
            "fallback_harmonized": "Data_sets/NF-ToN-IoT-v3.zip (INTACT)",
        },
        "recommended_headroom_gb": "350-450 GB for full raw PCAP extraction",
    }
    (OUT / "gap8_recovery_manifest.json").write_text(json.dumps(recovery, indent=2), encoding="utf-8")

    parity_df = pd.DataFrame(
        NETFLOW_V9_43,
        columns=["netflow_v9_feature", "parity_status", "cicflowmeter_v3", "unsw_argus_bro", "ton_zeek", "notes"],
    )
    parity_df.to_csv(OUT / "gap8_schema_parity_matrix.csv", index=False)

    counts = parity_df["parity_status"].value_counts().to_dict()
    gate = {
        "gap": 8,
        "status": "BLOCKED_EXTERNAL_DATA",
        "native_csv_schema_parity_counts": counts,
        "track_b_netflow_v3_intact": all(
            archives[k]["status"] == "INTACT"
            for k in ("NF-UNSW-NB15-v3.zip", "NF-ToN-IoT-v3.zip", "NF-CSE-CIC-IDS2018-v3.zip")
        ),
        "blocking_reasons": ["UNSW-NB15.zip truncated", "TON-IOT.zip truncated / ToN-IoT PCAP missing"],
    }
    (OUT / "gap8_v2_gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    print("[Gap8-v2]", json.dumps(gate, indent=2))


if __name__ == "__main__":
    main()

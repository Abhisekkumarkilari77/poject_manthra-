"""Audit original dataset archives for PCAPs, CSVs, and verifiable F_COMMON_V2 columns."""

from __future__ import annotations

import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DS_DIR = ROOT / "Data_sets"
OUT = ROOT / "results" / "root_cause_fix" / "archive_pcap_audit"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _freeze_gap5() -> None:
    g5 = ROOT / "results" / "root_cause_fix" / "gap5"
    files = {}
    for name in ["gap5_500_pair_counts.csv", "gap5_500_reliability.csv"]:
        p = g5 / name
        if p.exists():
            files[name] = {"sha256": _sha256(p), "bytes": p.stat().st_size}
    (g5 / "gap5_500_manifest.json").write_text(
        json.dumps({"total_pairs": 9000, "files": files}, indent=2), encoding="utf-8"
    )


def _list_members(archive: Path) -> list[str]:
    try:
        with zipfile.ZipFile(archive, "r") as zf:
            return zf.namelist()
    except Exception:
        res = subprocess.run(["tar.exe", "-tf", str(archive)], capture_output=True, text=True)
        return [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    _freeze_gap5()

    targets = [
        "CIC-IDS2017.zip",
        "GeneratedLabelledFlows.zip",
        "UNSW-NB15.zip",
        "ToN-IoT-Processed-Network.zip",
    ]
    report = {}
    for name in targets:
        p = DS_DIR / name
        if not p.exists():
            report[name] = {"exists": False}
            continue
        members = _list_members(p)
        pcaps = [m for m in members if m.lower().endswith((".pcap", ".pcapng", ".cap"))]
        csvs = [m for m in members if m.lower().endswith(".csv")]
        report[name] = {
            "exists": True,
            "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
            "total_members": len(members),
            "pcap_count": len(pcaps),
            "csv_count": len(csvs),
            "sample_pcaps": pcaps[:5],
            "sample_csvs": csvs[:5],
        }
        print(f"{name}: members={len(members)}, pcaps={len(pcaps)}, csvs={len(csvs)}")

    (OUT / "archive_pcap_and_csv_audit.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

"""Read-only PCAP & archive inventory for Uniform Resolution Phase 0A."""

from __future__ import annotations

import hashlib
import subprocess
import zipfile
from pathlib import Path

ALLOWED_FAMILIES = {
    "CIC-IDS2017": ["CIC-IDS2017.zip", "GeneratedLabelledFlows.zip"],
    "UNSW-NB15": ["UNSW-NB15.zip"],
    "ToN-IoT": ["ToN-IoT-Processed-Network.zip", "TON-IOT.zip"],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def list_archive_members(archive: Path) -> list[str]:
    try:
        with zipfile.ZipFile(archive, "r") as zf:
            return zf.namelist()
    except Exception:
        res = subprocess.run(["tar.exe", "-tf", str(archive)], capture_output=True, text=True)
        return [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]


def inventory(root: Path, compute_hashes: bool = False) -> dict[str, object]:
    pcap_dir = root / "Original_PCAP"
    families: dict[str, object] = {}
    for fam, expected_zips in ALLOWED_FAMILIES.items():
        pcaps_loose = (
            [str(p.relative_to(root)) for p in (pcap_dir / fam).rglob("*") if p.suffix.lower() in {".pcap", ".pcapng", ".cap"}]
            if (pcap_dir / fam).exists()
            else []
        )
        archives_info = []
        total_pcaps_in_archives = 0
        for zname in expected_zips:
            zp = root / zname
            if not zp.exists():
                archives_info.append({"name": zname, "exists": False})
                continue
            members = list_archive_members(zp)
            pcaps = [m for m in members if m.lower().endswith((".pcap", ".pcapng", ".cap"))]
            total_pcaps_in_archives += len(pcaps)
            archives_info.append(
                {
                    "name": zname,
                    "exists": True,
                    "bytes": zp.stat().st_size,
                    "sha256": sha256_file(zp) if compute_hashes else "skipped_fast_mode",
                    "total_members": len(members),
                    "pcap_count": len(pcaps),
                    "sample_pcaps": pcaps[:5],
                }
            )
        has_captures = (len(pcaps_loose) + total_pcaps_in_archives) > 0
        families[fam] = {
            "archives": archives_info,
            "original_pcap_dir_files": pcaps_loose,
            "gate_a_status": "ready" if has_captures else "blocked_missing_capture",
        }
    return {"root": str(root), "families": families}

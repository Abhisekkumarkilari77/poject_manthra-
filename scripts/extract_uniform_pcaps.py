"""Phase 0 & 1: Read-only, disk-safe streaming NFStream extraction for all 5 CIC PCAPs + UNSW 1.pcap."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from nfstream import NFStreamer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.proposed.flows import SETTINGS, UNIFORM, check_flows

OUT = ROOT / "results" / "uniform_resolution"
META_COLS = [
    "flow_id",
    "src_ip",
    "src_port",
    "dst_ip",
    "dst_port",
    "bidirectional_first_seen_ms",
    "bidirectional_last_seen_ms",
]


def _sha256_stream(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def discover_cic_pcaps(data_dir: Path) -> list[Path]:
    """Read-only discovery of all 5 CIC-IDS2017 PCAPs without moving/modifying files."""
    candidates = [
        data_dir / "Monday-WorkingHours.pcap",
        data_dir / "Tuesday-WorkingHours.pcap",
        data_dir / "Wednesday-workingHours.pcap",
        data_dir / "Thursday-WorkingHours.pcap",
        data_dir / "Original_PCAP" / "CIC-IDS2017" / "Friday-WorkingHours.pcap",
    ]
    found = [p for p in candidates if p.exists()]
    return found


def extract_capture(capture: Path, out_dir: Path, capture_id: str, max_nflows: int = 0) -> dict:
    """Stream-extract uniform NFStream features + separate metadata Parquet with checkpointing."""
    out_dir.mkdir(parents=True, exist_ok=True)
    feat_path = out_dir / f"{capture_id}_features.parquet"
    meta_path = out_dir / f"{capture_id}_meta.parquet"
    ckpt_path = out_dir / f"{capture_id}_manifest.json"

    with open(capture, "rb") as f:
        magic = f.read(4).hex()
    pcap_sha = _sha256_stream(capture)

    if feat_path.exists() and meta_path.exists() and ckpt_path.exists():
        ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if ckpt.get("pcap_sha256") == pcap_sha and ckpt.get("max_nflows", 0) == max_nflows:
            print(f"[Phase1] Cached {capture_id}: {ckpt['n_flows']} flows", flush=True)
            return ckpt

    t0 = time.perf_counter()
    cfg = {**SETTINGS}
    if max_nflows > 0:
        cfg["max_nflows"] = int(max_nflows)

    feat_rows = []
    meta_rows = []
    for flow in NFStreamer(source=str(capture), **cfg):
        feat_rows.append([flow.id, flow.bidirectional_first_seen_ms] + [getattr(flow, k) for k in UNIFORM])
        meta_rows.append([
            flow.id,
            flow.src_ip,
            int(flow.src_port),
            flow.dst_ip,
            int(flow.dst_port),
            int(flow.bidirectional_first_seen_ms),
            int(flow.bidirectional_last_seen_ms),
        ])

    df_feat = pd.DataFrame(feat_rows, columns=["flow_id", "first_seen_ms"] + UNIFORM)
    check_flows(df_feat)
    df_meta = pd.DataFrame(meta_rows, columns=META_COLS)

    df_feat.to_parquet(feat_path, index=False)
    df_meta.to_parquet(meta_path, index=False)

    info = {
        "capture_id": capture_id,
        "source_path": str(capture),
        "bytes": int(capture.stat().st_size),
        "magic_hex": magic,
        "pcap_sha256": pcap_sha,
        "nfstream_version": version("nfstream"),
        "settings": cfg,
        "n_flows": int(len(df_feat)),
        "max_nflows": int(max_nflows),
        "features_parquet": str(feat_path),
        "meta_parquet": str(meta_path),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    ckpt_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"[Phase1] Extracted {capture_id}: {len(df_feat):,} flows in {info['elapsed_s']}s", flush=True)
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0-1 Uniform PCAP Extraction")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "Data_sets")
    parser.add_argument("--max-nflows", type=int, default=0, help="0 = full capture")
    args = parser.parse_args()

    manifests = []
    # 1. All 5 CIC-IDS2017 PCAPs (read-only in-place)
    cic_pcaps = discover_cic_pcaps(args.data_dir)
    for p in cic_pcaps:
        cid = p.stem.lower().replace("-", "_")
        manifests.append(extract_capture(p, OUT / "extracted" / "cic", cid, max_nflows=args.max_nflows))

    # 2. UNSW-NB15 1.pcap (temporary stream unpack outside Data_sets, then deleted)
    unsw_zip = args.data_dir / "UNSW-NB15.zip"
    unsw_member = "UNSW-NB15 dataset/pcap files/pcaps 17-2-2015/1.pcap"
    tmp_dir = OUT / "tmp_unsw"
    tmp_pcap = tmp_dir / unsw_member
    unsw_ckpt = OUT / "extracted" / "unsw" / "unsw_1_manifest.json"
    if unsw_ckpt.exists() and json.loads(unsw_ckpt.read_text()).get("max_nflows", 0) == args.max_nflows:
        manifests.append(json.loads(unsw_ckpt.read_text()))
        print(f"[Phase1] Cached unsw_1: {manifests[-1]['n_flows']} flows", flush=True)
    else:
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            proc = subprocess.run(
                ["tar", "-xf", str(unsw_zip), "-C", str(tmp_dir), unsw_member],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0 or not tmp_pcap.exists():
                unsw_err = {
                    "capture_id": "unsw_1",
                    "source_path": f"{unsw_zip}::{unsw_member}",
                    "status": "blocked_corrupted_archive",
                    "reason": (proc.stderr or "tar extraction failed").strip(),
                    "n_flows": 0,
                }
                (OUT / "extracted" / "unsw").mkdir(parents=True, exist_ok=True)
                unsw_ckpt.write_text(json.dumps(unsw_err, indent=2), encoding="utf-8")
                manifests.append(unsw_err)
                print(f"[Phase1] UNSW-NB15 blocked_corrupted_archive: {unsw_err['reason']}", flush=True)
            else:
                manifests.append(extract_capture(tmp_pcap, OUT / "extracted" / "unsw", "unsw_1", max_nflows=args.max_nflows))
        finally:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)

    (OUT / "manifests").mkdir(parents=True, exist_ok=True)
    (OUT / "manifests" / "capture_manifest.json").write_text(json.dumps(manifests, indent=2), encoding="utf-8")
    print(f"[Phase1] Complete. Total captures extracted: {len(manifests)}", flush=True)


if __name__ == "__main__":
    main()

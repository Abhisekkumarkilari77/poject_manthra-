"""Phase 0A: Read-only Uniform Resolution inventory & Gate A check."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.pcap_inventory import inventory

OUT = ROOT / "results" / "uniform_resolution" / "extraction"


def main() -> None:
    parser = argparse.ArgumentParser(description="Uniform Resolution Phase 0A Inventory")
    parser.add_argument("--root", type=Path, default=ROOT / "Data_sets")
    parser.add_argument("--read-only", action="store_true")
    parser.add_argument("--hash", action="store_true")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    report = inventory(args.root, compute_hashes=args.hash)
    report["nfstream_installed"] = importlib.util.find_spec("nfstream") is not None

    out_path = OUT / "gate_a_inventory.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("nfstream_installed:", report["nfstream_installed"])
    for fam, info in report["families"].items():
        print(f"Gate A [{fam}]: {info['gate_a_status']} (loose_pcaps={len(info['original_pcap_dir_files'])})")


if __name__ == "__main__":
    main()

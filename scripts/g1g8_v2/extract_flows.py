"""Copy one capture at a time out of the truncated UNSW archive, check its hash and turn it into flows.

The copy is deleted after its flows are saved. Flows hold addresses, so they stay under Data_sets/ (ignored by git).
"""
import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Data_sets/raw_v2/flows"
CAPTURE = ROOT / "Data_sets/raw_v2/capture.pcap"


def main():
    import nfstream

    cfg = json.loads((ROOT / "configs/g1g8_v2/pilot.json").read_text())
    members = json.loads((ROOT / "results/final_gap_resolution_v9/unsw_members.json").read_text())
    opts = {k: v for k, v in cfg["extractor"].items() if k != "tool"}
    OUT.mkdir(parents=True, exist_ok=True)
    for n in cfg["captures"]:
        target = OUT / f"{n}.parquet"
        if target.exists():
            continue
        (m,) = [x for x in members if x["member"].endswith(f"pcaps {cfg['capture_day']}/{n}.pcap")]
        assert m["verified"]
        t, h, left = time.time(), hashlib.sha256(), m["bytes"]
        with (ROOT / "Data_sets/UNSW-NB15.zip").open("rb") as src, CAPTURE.open("wb") as dst:
            src.seek(m["offset"])
            while left:
                block = src.read(min(left, 1 << 22))
                h.update(block)
                dst.write(block)
                left -= len(block)
        assert h.hexdigest() == m["sha256"], f"hash mismatch on {n}.pcap"
        d = nfstream.NFStreamer(source=str(CAPTURE), **opts).to_pandas()
        d.to_parquet(target.with_suffix(".tmp"))
        target.with_suffix(".tmp").replace(target)
        CAPTURE.unlink()
        print(f"{n}.pcap: {len(d)} flows in {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()

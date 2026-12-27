"""Sample the IoT-23 flows used by the test. No label is read.

    python -I scripts/external_iot23/extract.py <archive.tar.gz> <new output folder>
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.xids.external import iot23  # noqa: E402

if __name__ == "__main__":
    archive, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=False)
    table, rows = iot23.extract(archive)
    table.to_parquet(out / "features.parquet", index=False)
    (out / "audit.json").write_text(json.dumps(dict(labels_parsed=False, flows=len(table), usable_by_capture=rows, kept_by_capture=table.capture.value_counts().to_dict()), indent=1))
    print("done", len(table))

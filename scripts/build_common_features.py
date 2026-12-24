"""Validate F_COMMON_V2 contract across CIC-IDS2017, UNSW-NB15, and ToN-IoT."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features.harmonized_features import F_COMMON_V2_COLUMNS, extract_f_common_v2

OUT = ROOT / "results" / "root_cause_fix" / "f_common_v2"


def _sample_csv_from_zip(zip_path: Path, member_filter: str, nrows: int = 2000) -> pd.DataFrame:
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = [m for m in zf.namelist() if m.lower().endswith(".csv") and member_filter.lower() in m.lower()]
            if not members:
                members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
            with zf.open(members[0]) as f:
                return pd.read_csv(f, nrows=nrows, low_memory=False)
    except zipfile.BadZipFile:
        res = subprocess.run(["tar.exe", "-tf", str(zip_path)], capture_output=True, text=True, check=True)
        members = [m.strip() for m in res.stdout.splitlines() if m.strip().lower().endswith(".csv") and member_filter.lower() in m.lower()]
        proc = subprocess.Popen(["tar.exe", "-xOf", str(zip_path), members[0]], stdout=subprocess.PIPE)
        lines = []
        assert proc.stdout is not None
        for _ in range(nrows + 1):
            ln = proc.stdout.readline()
            if not ln:
                break
            lines.append(ln)
        proc.terminate()
        return pd.read_csv(io.BytesIO(b"".join(lines)), low_memory=False)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sources = {
        "cic": (ROOT / "Data_sets" / "CIC-IDS2017.zip", ".csv"),
        "unsw": (ROOT / "Data_sets" / "UNSW-NB15.zip", "UNSW_NB15_training-set.csv"),
        "ton": (ROOT / "Data_sets" / "ToN-IoT-Processed-Network.zip", ".csv"),
    }
    summary = {}
    for ds, (zp, filt) in sources.items():
        if not zp.exists():
            summary[ds] = {"exists": False}
            continue
        try:
            df_raw = _sample_csv_from_zip(zp, filt, nrows=2000)
            feat = extract_f_common_v2(df_raw, ds)
            summary[ds] = {
                "exists": True,
                "sample_rows": len(feat),
                "columns": list(feat.columns),
                "nulls": int(feat.isna().sum().sum()),
                "means": {k: round(float(feat[k].mean()), 4) for k in F_COMMON_V2_COLUMNS[:7]},
            }
            print(f"[F_COMMON_V2] {ds}: rows={len(feat)}, cols={len(feat.columns)}, nulls={summary[ds]['nulls']}")
        except Exception as exc:
            summary[ds] = {"exists": True, "error": str(exc)}
            print(f"[F_COMMON_V2] {ds}: ERROR {exc}")

    (OUT / "f_common_v2_contract.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

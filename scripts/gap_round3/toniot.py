"""ToN-IoT flows: a label-free capped sample, and labels of asked rows only.

    python scripts/gap_round3/toniot.py <archive.zip> <new output folder>
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/external_iot23")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import audit  # noqa: E402  (scripts/external_iot23/audit.py: cleaning)
from src.xids.data import PRIMITIVES  # noqa: E402
from src.xids.external import iot23  # noqa: E402  (keep, signature)

PER_FILE, SALT = 20_000, 20261227
COLUMNS = dict(ts="ts", proto="proto", duration="duration", src_pkts="orig_pkts", src_ip_bytes="orig_ip_bytes",
               dst_pkts="resp_pkts", dst_ip_bytes="resp_ip_bytes")


def files(z):
    return sorted((n for n in z.namelist() if n.endswith(".csv")), key=lambda n: int(n.rsplit("_", 1)[1][:-4]))


def chunks(z, name, columns):
    """Chunks of the asked columns only. The index is the data row number within the file."""
    with z.open(name) as f:
        yield from pd.read_csv(f, usecols=list(columns), dtype=str, chunksize=500_000, encoding="utf-8-sig")


def extract(archive, size=PER_FILE):
    """One table of at most `size` usable tcp/udp flows per file. Label columns are never parsed."""
    parts, rows = [], {}
    with zipfile.ZipFile(archive) as z:
        for number, name in enumerate(files(z)):
            short, buffer = name.rsplit("/", 1)[-1], None
            for chunk in chunks(z, name, COLUMNS):
                d, counts, _, _ = audit.clean(chunk.rename(columns=COLUMNS))
                uid = d.index.to_numpy(np.int64)
                d = d.assign(uid=uid, ts=pd.to_numeric(chunk.ts.loc[d.index]).to_numpy(float), group=iot23.signature(d))
                d["priority"] = pd.util.hash_array(uid + number * 100_000_000) ^ np.uint64(SALT * 0x9E3779B97F4A7C15 % 2 ** 64)
                buffer = iot23.keep(buffer, d, size)
                rows[short] = rows.get(short, 0) + counts["usable"]
            if buffer is not None and len(buffer):
                parts.append(buffer.assign(capture=short))
            print(short, rows.get(short, 0), 0 if buffer is None else len(buffer), flush=True)
    d = pd.concat(parts, ignore_index=True)
    d = iot23.keep(None, d, len(d)).sort_values(["ts", "capture", "uid"], kind="stable")
    return d[["capture", "uid", "ts", *PRIMITIVES, "group"]].reset_index(drop=True), rows


def labels(archive, wanted: pd.DataFrame) -> pd.DataFrame:
    """y (1 = attack) and attack type ('-' for normal) of exactly the rows in wanted (columns capture, uid), in the same order."""
    ask = {c: g.uid.to_numpy() for c, g in wanted.groupby("capture")}
    found = []
    with zipfile.ZipFile(archive) as z:
        for name in files(z):
            short = name.rsplit("/", 1)[-1]
            if short not in ask:
                continue
            for chunk in chunks(z, name, ("label", "type")):
                c = chunk[chunk.index.isin(ask[short])]
                if not c.label.isin(["0", "1"]).all():
                    raise ValueError(f"{short}: unknown label")
                found.append(pd.DataFrame(dict(capture=short, uid=c.index, y=c.label.astype(int),
                                               family=np.where(c.label == "0", "-", c["type"].astype(str)))))
            print("labels", short, len(ask[short]), flush=True)
    got = wanted[["capture", "uid"]].merge(pd.concat(found), on=["capture", "uid"], how="left")
    if got.y.isna().any():
        raise ValueError(f"{int(got.y.isna().sum())} asked rows have no label")
    return got[["y", "family"]].astype({"y": int})


if __name__ == "__main__":
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=False)
    table, rows = extract(sys.argv[1])
    table.to_parquet(out / "features.parquet", index=False)
    (out / "audit.json").write_text(json.dumps(dict(labels_parsed=False, usable=rows, flows=len(table),
                                                    signatures=int(table.group.nunique())), indent=1))
    print("kept", len(table))

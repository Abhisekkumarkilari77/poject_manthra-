"""Recover only intact processed ToN-IoT network members from this stored streaming ZIP."""
from collections import Counter
from pathlib import Path
import hashlib
import io
import json
import mmap
import struct
import xml.etree.ElementTree as ET
import zipfile
import zlib

import pandas as pd
import yaml

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
SOURCE = ROOT / "Data_sets/TON-IOT.zip"
DEST = ROOT / "Data_sets/ToN-IoT-Processed-Network.zip"
PREFIX = "TON_IoT datasets/Processed_datasets/Processed_Network_dataset/"
NAMES = {PREFIX + f"Network_dataset_{n}.csv" for n in range(1, 24)}
STATS = "TON_IoT datasets/Description_stats_datasets/Description_stats_Network_dataset/Statistics of Network Records.docx"
LOCAL, END = b"PK\x03\x04", b"PK\x07\x08"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def locate(buf, name):
    encoded = name.encode()
    # Headers may contain arbitrary binary metadata. Match both filename and local signature.
    pos = buf.find(encoded)
    while pos >= 30 and buf[pos - 30 : pos - 26] != LOCAL:
        pos = buf.find(encoded, pos + 1)
    check(pos >= 30, "Missing local header: " + name)
    offset = pos - 30
    flags, method = struct.unpack_from("<HH", buf, offset + 6)
    size, extra = struct.unpack_from("<HH", buf, offset + 26)
    check(size == len(encoded) and flags == 0x808 and method == 0, "Unsupported stream format")
    start = pos + size + extra
    end = buf.find(END, start)
    while end >= 0:
        crc, stored, actual = struct.unpack_from("<III", buf, end + 4)
        if stored == actual == end - start and buf[end + 16 : end + 20] == LOCAL:
            return start, end, crc
        end = buf.find(END, end + 1)
    raise ValueError("No complete data descriptor: " + name)


def official_counts(buf):
    start, end, crc = locate(buf, STATS)
    data = buf[start:end]
    check(zlib.crc32(data) == crc, "Source statistics CRC mismatch")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        xml = ET.fromstring(z.read("word/document.xml"))
    counts = {}
    for row in xml.findall(".//{*}tr"):
        cells = [
            "".join(s.text or "" for s in c.findall(".//{*}t")).strip()
            for c in row.findall("./{*}tc")
        ]
        if len(cells) >= 2 and cells[0].isdigit():
            counts[cells[1]] = int(cells[0])
    check(len(counts) == 10 and sum(counts.values()) == 22339021, "Unexpected source statistics")
    return counts, hashlib.sha256(data).hexdigest()


def extract(buf, name, zipout):
    start, end, expected = locate(buf, name)
    sha = hashlib.sha256()
    crc = 0
    info = zipfile.ZipInfo(name)
    info.compress_type = zipfile.ZIP_STORED
    info.file_size = end - start
    with zipout.open(info, "w") as stream:
        for p in range(start, end, 4 << 20):
            chunk = buf[p : min(p + (4 << 20), end)]
            sha.update(chunk)
            crc = zlib.crc32(chunk, crc)
            stream.write(chunk)
    check(crc == expected, "Original CRC mismatch: " + name)
    return dict(
        member=name, offset=start, bytes=end - start, crc32=f"{crc:08x}", sha256=sha.hexdigest()
    )


def inspect(z, name):
    counts = Counter()
    for df in pd.read_csv(
        z.open(name),
        encoding="utf-8-sig",
        chunksize=100000,
        usecols=["type", "label", "duration", "src_pkts", "dst_pkts"],
        low_memory=False,
    ):
        check(not df[["label", "type"]].isna().any().any(), "Missing label: " + name)
        check(df.label.eq(df.type.ne("normal").astype(int)).all(), "Label mismatch: " + name)
        counts.update(df.type.value_counts().to_dict())
    return counts


def main():
    check(not DEST.exists(), "Existing output left untouched: " + str(DEST))
    stage = DEST.with_suffix(".partial")
    src_audit = json.loads((ROOT / "results/dataset_audit/archive_integrity.json").read_text())[
        "ton"
    ]
    check(set(src_audit["selected_csv_members"]) == NAMES, "Unexpected CSV inventory")
    with SOURCE.open("rb") as src:
        sha = hashlib.file_digest(src, "sha256").hexdigest()
    check(sha == src_audit["sha256"], "Input changed since project archive audit")
    print("Source SHA-256 verified", flush=True)
    with SOURCE.open("rb") as src, mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        expected, stats_sha = official_counts(buf)
        records = []
        with zipfile.ZipFile(stage, "x") as zipout:
            for name in sorted(NAMES):
                records.append(extract(buf, name, zipout))
                print(Path(name).name, "verified", flush=True)
    actual = Counter()
    with zipfile.ZipFile(stage) as z:
        check(set(z.namelist()) == NAMES and len(z.namelist()) == 23, "Network inventory mismatch")
        for r in records:
            member_counts = inspect(z, r["member"])
            r.update(counts=dict(member_counts), rows=sum(member_counts.values()))
            actual.update(member_counts)
            print(Path(r["member"]).name, r["rows"], "rows", flush=True)
    equal = dict(actual) == expected
    evidence = dict(
        source=SOURCE.name,
        source_status="incomplete",
        source_sha256=sha,
        scope="Processed network CSV files only. Not a replacement for the complete distribution.",
        statistics_member=STATS,
        statistics_sha256=stats_sha,
        expected_counts=expected,
        observed_counts=dict(actual),
        row_count=sum(actual.values()),
        counts_match=equal,
        members=records,
    )
    (OUT / "recovery.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf8")
    check(equal, "Counts differ from the supplied statistics. Inspect recovery.json before use.")
    stage.rename(DEST)
    cfg = yaml.safe_load((ROOT / "configs/dataset_config.yaml").read_text())
    cfg.update(
        dataset_audit_root="results/v3/gap1/audit",
        manifest_path="results/v3/gap1/dataset_manifest.json",
        quality_reports_root="results/v3/gap1/quality",
    )
    cfg["datasets"]["ton"].update(
        dir=DEST.relative_to(ROOT).as_posix(),
        version="Processed_Network_dataset (23 CRC-verified local members)",
    )
    (OUT / "network_only.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf8")
    print("All ten counts matched", sum(actual.values()))


if __name__ == "__main__":
    main()

"""Read-only local ZIP record inspection. Never trust unverified payloads."""
import hashlib
import json
import struct
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data_sets"
OLD = ROOT / "results/uniform_resolution"
OUT = ROOT / "results/final_gap_resolution_v9"
OUT.mkdir(exist_ok=True)
BLOCK = 4 << 20


def save(name, data):
    p = OUT / name
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(p)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inspect_local(path):
    records = []
    with path.open("rb") as f:
        while (header := f.read(30))[:4] == b"PK\x03\x04" and len(header) == 30:
            flags, method, crc, size, raw, n, extra = struct.unpack_from(
                "<HH4xIIIHH", header, 6
            )
            name = f.read(n).decode("utf8", "replace")
            ext = f.read(extra)
            wide = size == 0xFFFFFFFF
            if wide and ext.startswith(b"\x01\x00\x10\x00"):
                raw, size = struct.unpack_from("<QQ", ext, 4)
            start = f.tell()
            row = dict(member=name, offset=start, verified=False)
            records.append(row)
            if flags & 1 or method != 0 or size == 0xFFFFFFFF:
                row["stop"] = "unsupported encoding"
                break
            h = hashlib.sha256()
            check = 0
            descriptor = wide and flags & 8
            if wide or not flags & 8:
                row["expected_bytes"] = size
            if descriptor:
                flags &= ~8
            while True:
                pos = f.tell()
                buf = f.read(BLOCK if flags & 8 else min(BLOCK, size - (pos - start)))
                if flags & 8:
                    idx = buf.find(b"PK\x07\x08")
                    while idx >= 0 and idx + 16 <= len(buf):
                        crc, size, raw = struct.unpack_from("<III", buf, idx + 4)
                        if size == raw == pos + idx - start and crc == zlib.crc32(
                            buf[:idx], check
                        ):
                            buf = buf[:idx]
                            f.seek(pos + idx + 16)
                            flags &= ~8
                            break
                        idx = buf.find(b"PK\x07\x08", idx + 1)
                    if flags & 8 and len(buf) == BLOCK:
                        buf = buf[:-15]
                        f.seek(pos + len(buf))
                h.update(buf)
                check = zlib.crc32(buf, check)
                if not buf or (not flags & 8 and pos + len(buf) - start == size):
                    break
            row.update(bytes=pos + len(buf) - start, sha256=h.hexdigest())
            if descriptor:
                trailer = f.read(24)
                if len(trailer) != 24 or trailer[:4] != b"PK\x07\x08":
                    row["stop"] = "incomplete payload or missing ZIP64 descriptor"
                    break
                crc, size, raw = struct.unpack_from("<IQQ", trailer, 4)
            row["verified"] = (
                not flags & 8 and size == raw == row["bytes"] and check == crc
            )
            row.update(expected_crc32=f"{crc:08x}", computed_crc32=f"{check:08x}")
            if not row["verified"]:
                break
    return records


def integrity():
    archives = {}
    for name in [
        "UNSW-NB15.zip",
        "TON-IOT.zip",
        "ToN-IoT-Processed-Network.zip",
        "GeneratedLabelledFlows.zip",
        "CIC-IDS2017.zip",
    ]:
        p = DATA / name
        if not p.exists():
            archives[name] = dict(missing=True)
            continue
        rec = archives[name] = dict(
            bytes=p.stat().st_size, central_directory=zipfile.is_zipfile(p)
        )
        if rec["central_directory"]:
            with zipfile.ZipFile(p) as z:
                rec.update(members=z.namelist(), first_bad_crc=z.testzip())
        else:
            rec["local"] = inspect_local(p)
        save("archives.json", archives)
        print(name, len(rec.get("local", [])), flush=True)
    captures = []
    for p in sorted((OLD / "extracted/cic").glob("*manifest.json")):
        m = json.loads(p.read_text())
        file = Path(m["source_path"])
        m["actual_sha256"] = digest(file) if file.is_file() else None
        m["verified"] = m["actual_sha256"] == m["pcap_sha256"]
        captures.append(m)
        print(file, m["verified"], flush=True)
    save("cic_captures.json", captures)
    save("DATASET_INTEGRITY_REPORT.json", archives)


if __name__ == "__main__":
    integrity()

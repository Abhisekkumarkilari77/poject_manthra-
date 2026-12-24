"""Stream verified stored PCAPs to isolated temporary files for NFStream."""
import json
import shutil
import struct
import tempfile
from scripts.v9_integrity import DATA, OUT, digest, save, BLOCK
from scripts.extract_uniform_pcaps import extract_capture, SETTINGS
from importlib.metadata import version


def packets(path):
    count = 0
    with path.open("rb") as f:
        header = f.read(24)
        if header[:4] != b"\xd4\xc3\xb2\xa1" or len(header) != 24:
            raise ValueError("Unexpected classic pcap header")
        snap = struct.unpack_from("<I", header, 16)[0]
        end = path.stat().st_size
        while f.tell() < end:
            _, us, size, original = struct.unpack("<IIII", f.read(16))
            if (
                us >= 1000000
                or not 0 < size <= min(original, snap)
                or f.tell() + size > end
            ):
                raise ValueError("Invalid packet boundary")
            f.seek(size, 1)
            count += 1
    if not count:
        raise ValueError("Empty capture")
    return count


def recover(members, archive="UNSW-NB15.zip", family="unsw"):
    cache = OUT / family
    cache.mkdir(exist_ok=True)
    for m in members:
        if not m["verified"] or not m["member"].lower().endswith(".pcap"):
            continue
        key = family + "_" + m["sha256"][:16]
        record = cache / (key + "_manifest.json")
        if record.exists():
            prior = json.loads(record.read_text())
            if (
                all(
                    prior.get("member", {}).get(k) == m.get(k)
                    for k in ["member", "sha256", "bytes", "offset", "verified"]
                )
                and prior.get("settings") == SETTINGS
                and prior.get("nfstream_version") == version("nfstream")
                and all(
                    digest(cache / k) == v for k, v in prior.get("hashes", {}).items()
                )
                and len(prior.get("hashes", {})) == 2
            ):
                continue
            raise ValueError("Untrusted checkpoint " + key)
        if shutil.disk_usage(cache).free < m["bytes"] + 2_000_000_000:
            raise OSError("Insufficient scratch space")
        print(m["member"], flush=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            path = cache.parent.resolve() / tmp / "slice.pcap"
            with (DATA / archive).open("rb") as src, path.open("xb") as dst:
                src.seek(m["offset"])
                remaining = m["bytes"]
                while remaining:
                    chunk = src.read(min(remaining, BLOCK))
                    if not chunk:
                        raise EOFError
                    dst.write(chunk)
                    remaining -= len(chunk)
            if digest(path) != m["sha256"]:
                raise ValueError("Member changed")
            count = packets(path)
            info = extract_capture(path, path.parent, key)
            hashes = {}
            for col in ["features_parquet", "meta_parquet"]:
                from pathlib import Path

                p = Path(info[col])
                hashes[p.name] = digest(p)
                target = cache / p.name
                if target.exists():
                    if digest(target) != hashes[p.name]:
                        raise ValueError("Checkpoint conflict")
                else:
                    p.rename(target)
                info[col] = str(target)
            info.update(
                source_path=archive + "::" + m["member"],
                member=m,
                packets=count,
                hashes=hashes,
            )
            save(record.relative_to(OUT), info)
            print(count, info["n_flows"], flush=True)


if __name__ == "__main__":
    recover(json.loads((OUT / "unsw_members.json").read_text()))

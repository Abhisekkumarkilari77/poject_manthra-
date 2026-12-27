"""Label-free check of IoT-23 connection logs, read in one pass straight from the archive.

    python -I scripts/external_iot23/audit.py <archive.tar.gz> <result.json>

Only the seven traffic columns are parsed. Cleaning and the 20-copy limit follow src.xids.data.build.
"""
import io
import json
import sys
import tarfile

import numpy as np
import pandas as pd

WANT = ["ts", "proto", "duration", "orig_pkts", "orig_ip_bytes", "resp_pkts", "resp_ip_bytes"]
PRIMITIVES = ["duration_s", "fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes", "is_udp"]
SMALLEST_PACKET, COPIES, LIMIT = 46, 20, 40_000_000


class Rest(io.RawIOBase):
    """The first data line, already read, followed by the rest of the member."""

    def __init__(self, first, rest):
        self.first, self.rest = first, rest

    def readable(self):
        return True

    def readinto(self, buffer):
        data = self.first[:len(buffer)] if self.first else self.rest.read(len(buffer))
        self.first = self.first[len(data):]
        buffer[:len(data)] = data
        return len(data)


class Signatures:
    """Hash of every distinct flow and how often it occurred, never counted above COPIES."""

    def __init__(self):
        self.key, self.count, self.full = np.empty(0, np.uint64), np.empty(0, np.int64), False

    def add(self, keys, counts):
        if self.full:
            return
        self.key, where = np.unique(np.concatenate([self.key, keys]), return_inverse=True)
        self.count = np.minimum(np.bincount(where, weights=np.concatenate([self.count, counts])), COPIES).astype(np.int64)
        self.full = len(self.key) > LIMIT


def clean(c):
    """One chunk of raw text columns -> primitives of its usable tcp/udp flows, and counts of what was left out."""
    c = c[~c.ts.str.startswith("#", na=False)]
    num = c.drop(columns="proto").apply(pd.to_numeric, errors="coerce")
    keep = c.proto.isin(["tcp", "udp"])
    n, k = num[keep], c.proto[keep]
    counts = dict(rows=len(c), other_protocol=int((~keep).sum()), no_duration=int(n.duration.isna().sum()),
                  no_packets_or_bytes=int(n[["orig_pkts", "orig_ip_bytes", "resp_pkts", "resp_ip_bytes"]].isna().any(axis=1).sum()))
    d = pd.DataFrame(dict(duration_s=n.duration.fillna(0), fwd_packets=n.orig_pkts, bwd_packets=n.resp_pkts,
                          fwd_bytes=n.orig_ip_bytes, bwd_bytes=n.resp_ip_bytes, is_udp=(k == "udp").astype(int)))
    valid = np.isfinite(d.to_numpy(float)).all(1) & (d.to_numpy(float) >= 0).all(1) & (d.fwd_packets + d.bwd_packets > 0)
    counts["invalid"] = int((~valid).sum())
    d = d[valid].copy()
    short = 0
    for side in ("fwd", "bwd"):
        packets, volume = d[side + "_packets"], d[side + "_bytes"]
        short += int(((packets > 0) & (volume < 28 * packets)).sum())  # less than an IP and UDP header
        d[side + "_bytes"] = np.where(packets > 0, np.maximum(volume, SMALLEST_PACKET * packets), 0)
    counts |= dict(usable=len(d), udp=int(d.is_udp.sum()), bytes_below_headers=short)
    return d, counts, num.ts.min(), num.ts.max()


def read_log(stream):
    """Chunks of the wanted columns of one Zeek log."""
    fields, line = None, stream.readline()
    while line.startswith(b"#"):
        if line.startswith(b"#fields"):
            fields = line.decode().split()[1:]
        line = stream.readline()
    if fields is None or not line:
        return
    use = [fields.index(name) for name in WANT]
    reader = pd.read_csv(io.BufferedReader(Rest(line, stream), 1 << 20), sep="\t", header=None, usecols=use,
                         dtype=str, chunksize=1_000_000, quoting=3, on_bad_lines="skip")
    for chunk in reader:
        chunk = chunk[use]
        chunk.columns = WANT
        yield chunk


def audit(archive, out):
    total, captures = Signatures(), []
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if not (member.isfile() and member.name.endswith("conn.log.labeled")):
                continue
            info = dict(capture=member.name.split("/")[-3] if member.name.count("/") > 1 else member.name, ts_min=None, ts_max=None)
            own = Signatures()
            for chunk in read_log(tar.extractfile(member)):
                d, counts, low, high = clean(chunk)
                for key, value in counts.items():
                    info[key] = info.get(key, 0) + value
                if np.isfinite(low):
                    info["ts_min"], info["ts_max"] = min(low, info["ts_min"] or low), max(high, info["ts_max"] or high)
                keys, n = np.unique(pd.util.hash_pandas_object(d[PRIMITIVES].round(6), index=False).to_numpy(), return_counts=True)
                own.add(keys, n)
            total.add(own.key, own.count)
            info |= dict(signatures=len(own.key), kept=int(own.count.sum()))
            captures.append(info)
            print(info["capture"], info.get("rows", 0), info["signatures"], flush=True)
            summary = dict(labels_parsed=False, captures=captures, signatures=len(total.key), kept=int(total.count.sum()), count_is_lower_bound=total.full)
            with open(out, "w") as f:
                json.dump(summary, f, indent=1)
    print("done", len(captures), "captures")


if __name__ == "__main__":
    audit(sys.argv[1], sys.argv[2])

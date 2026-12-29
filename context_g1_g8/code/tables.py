"""Step 1 of PLAN.md: one table per network. usage: tables.py iot23|toniot|nidd|cic|unsw

Existing files are only read. Addresses and ports become anonymous numbers, used for counting and for splitting, never as inputs.
Label columns are not read, except for IoT-23 (new sample), where the sampled flows' labels go to a file of their own.
"""
import io
import json
import sys
import tarfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE / "code"), str(ROOT), str(ROOT / "scripts/external_iot23")]
import context  # noqa: E402
from src.data.ip_bytes import cic_ip_bytes, unsw_ip_bytes  # noqa: E402
from src.xids.features import features  # noqa: E402

DATA = HERE / "data"
P = ["duration_s", "fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes", "is_udp"]
OLD = ROOT / "results/final_gap_campaign"
SET = json.loads((HERE / "settings.json").read_text(encoding="utf-8"))["tables"]
HOLDOUT = dict(salt=1592598566, tenths=2)  # configs/xids_final.yaml


def signature(d):
    return pd.util.hash_pandas_object(d[P].round(6), index=False).to_numpy()


def is_open(group):
    return pd.util.hash_array(group ^ np.uint64(HOLDOUT["salt"])) % 10 >= HOLDOUT["tenths"]


def usable(d):
    """The cleaning of src.xids.data.build: tcp and udp only, small packets floored, impossible rows left out."""
    d = d[d.is_udp >= 0].copy()
    for s in ("fwd", "bwd"):
        n = d[f"{s}_packets"]
        d[f"{s}_bytes"] = np.where(n > 0, np.maximum(d[f"{s}_bytes"], 46 * n), 0)
    v = d[P].to_numpy(float)
    return d[np.isfinite(v).all(1) & (v >= 0).all(1) & (v[:, 1] + v[:, 2] > 0)]


def hashed(column):
    """64-bit number per text value; missing stays 0."""
    c = column.astype("category")
    return np.r_[pd.util.hash_array(c.cat.categories.astype(str).to_numpy(object)), np.uint64(0)][c.cat.codes.to_numpy()]


def compact(d, start):
    """What counting needs, for the open groups only. `row` is the caller's flow number."""
    group = signature(d)
    good = (d.s != 0) & (d.r != 0) & np.isfinite(start)
    keep = is_open(group) & good
    kind = pd.util.hash_pandas_object(d[P[1:5]], index=False).to_numpy()
    out = dict(s=d.s.to_numpy()[keep], r=d.r.to_numpy()[keep], port=d.port.to_numpy()[keep], kind=kind[keep], group=group[keep],
               minute=np.floor((start + d.duration_s.to_numpy()) / 60)[keep].astype(np.int32), no_reply=(d.bwd_packets.to_numpy() == 0)[keep],
               row=d.row.to_numpy()[keep])
    return out, d[keep], dict(flows=len(d), with_time_and_hosts=int(good.sum()), open=int(is_open(group).sum()))


def count(c, asked, seed, recount):
    """Uses up c."""
    minute, group = c["minute"][asked], c.pop("group")[asked]
    both = pd.factorize(np.r_[c.pop("s"), c.pop("r")])[0].astype(np.int32)
    n = len(both) // 2
    d = dict(sender=both[:n].copy(), receiver=both[n:].copy(), port=context.codes(c.pop("port")).astype(np.int32), minute=c.pop("minute"),
             no_reply=c.pop("no_reply"), kind=context.codes(c.pop("kind")).astype(np.int32))
    del both
    sender, receiver = d["sender"][asked], d["receiver"][asked]
    plain, relative, tested, worst = context.inputs_in_slices(d, asked, recount=recount, seed=seed)
    return dict(plain=plain, relative=relative, sender=sender, receiver=receiver, minute=minute, group=group), tested, worst


def save(name, parts, audit, began):
    """parts: list of dicts of arrays with the same keys."""
    DATA.mkdir(exist_ok=True)
    whole = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    np.savez(DATA / f"{name}.npz", **whole)
    audit |= dict(sampled=len(whole["row"]), seconds=round(time.time() - began), address_share=audit["with_time_and_hosts"] / audit["flows"],
                  open_share=audit["open"] / audit["flows"])
    assert audit["address_share"] >= 0.99 and audit["largest_recount_difference"] < 1e-3 and audit["old_inputs_equal"]
    (HERE / "results" / f"table_{name}.json").write_text(json.dumps(audit, indent=1), encoding="utf-8")
    print(name, json.dumps(audit), flush=True)


def add(audit, more):
    for k, v in more.items():
        audit[k] = audit.get(k, 0) + v


def join_chunks(chunks):
    return {k: np.concatenate([c.pop(k) for c in chunks]) for k in list(chunks[0])}  # frees memory as it goes


# IoT-23 -----------------------------------------------------------------------------------------------------------
def zeek(stream, names, most):
    """Typed chunks of one Zeek log, at most `most` rows."""
    from audit import Rest
    line = stream.readline()
    while line.startswith(b"#"):
        if line.startswith(b"#fields"):
            fields = line.decode().rstrip("\n").split("\t")[1:]
        line = stream.readline()
    if not line:
        return
    where = {fields.index(old): new for old, new in names.items()} | {len(fields) - 1: "tail"}
    kinds = {i: "category" if n in ("s", "r", "proto", "tail") else str if n == "row" else float for i, n in where.items()}
    reader = pd.read_csv(io.BufferedReader(Rest(line, stream), 1 << 20), sep="\t", header=None, usecols=list(where), dtype=kinds,
                         na_values=["-"], keep_default_na=False, quoting=3, on_bad_lines="skip", chunksize=1_000_000, comment="#")
    seen = 0
    for c in reader:
        c = c.rename(columns=where).head(most - seen)
        seen += len(c)
        yield c
        if seen >= most:
            return


ZEEK = {"ts": "ts", "uid": "row", "id.orig_h": "s", "id.resp_h": "r", "id.resp_p": "port", "proto": "proto", "duration": "duration_s",
        "orig_pkts": "fwd_packets", "orig_ip_bytes": "fwd_bytes", "resp_pkts": "bwd_packets", "resp_ip_bytes": "bwd_bytes"}


def from_zeek(c):
    c = c.assign(is_udp=c.proto.astype(str).map({"tcp": 0, "udp": 1}).fillna(-1).astype(int), duration_s=c.duration_s.fillna(0),
                 s=hashed(c.s), r=hashed(c.r))
    return usable(c).astype({k: np.int64 for k in P[1:]})  # whole numbers, as in the existing tables: the group hash depends on it


def sample(buffer, d, size=20_000, copies=20):
    d = pd.concat([buffer, d], ignore_index=True) if buffer is not None else d
    d = d.sort_values(["priority", "row"], kind="stable")
    return d[d.groupby("group").cumcount() < copies].head(size)


def iot23():
    began, audit, parts, labels, per = time.time(), dict(recounted=0, largest_recount_difference=0.0), [], [], {}
    with tarfile.open(ROOT / "Data_sets/IoT-23/iot_23_datasets_small.tar.gz", "r|gz") as tar:
        for member in tar:
            if not (member.isfile() and member.name.endswith("conn.log.labeled")):
                continue
            capture = member.name.split("/")[-3]
            chunks, buffer, offset = [], None, 0
            for raw in zeek(tar.extractfile(member), ZEEK, SET["iot23_rows"]):
                d = from_zeek(raw)
                c, kept, found = compact(d, d.ts.to_numpy())
                add(audit, found)
                per[capture] = per.get(capture, 0) + found["flows"]
                uid = c.pop("row")
                kept = kept[[*P, "tail"]].assign(tail=kept["tail"].astype(str), group=c["group"], row=uid, place=offset + np.arange(len(kept)),
                                                priority=pd.util.hash_array(uid.astype(object)) ^ np.uint64(20261227 * 0x9E3779B97F4A7C15 % 2 ** 64))
                buffer = sample(buffer, kept)
                offset += len(kept)
                chunks.append(c)
            c = join_chunks(chunks)
            got, tested, worst = count(c, buffer.place.to_numpy(), len(parts), SET["recount_flows"] // 23 + 1)
            audit["recounted"] += tested
            audit["largest_recount_difference"] = max(audit["largest_recount_difference"], worst)
            for k in ("sender", "receiver"):  # every capture is a network of its own
                got[k] = got[k].astype(np.int64) + len(parts) * 100_000_000
            parts.append(got | dict(p=buffer[P].to_numpy(float), row=buffer.row.to_numpy().astype("U20"), capture=np.full(len(buffer), len(parts))))
            words = buffer["tail"].str.split()
            label = words.str[-2].str.lower()
            assert label.isin(["benign", "malicious"]).all()
            labels.append(dict(y=(label == "malicious").to_numpy(np.int8), family=np.where(label == "malicious", words.str[-1], "-").astype("U64")))
            print(capture, per[capture], len(buffer), round(time.time() - began), flush=True)
    old = pd.read_parquet(OLD / "iot23_flows_20261227/features.parquet").set_index("uid")
    rows, p = np.concatenate([q["row"] for q in parts]), np.concatenate([q["p"] for q in parts])
    both = np.isin(rows, old.index.to_numpy(str))
    audit |= dict(captures=per, also_in_old_table=int(both.sum()), old_inputs_equal=bool((old.loc[rows[both], P].to_numpy(float) == p[both]).all()))
    DATA.mkdir(exist_ok=True)
    np.savez(DATA / "iot23_y.npz", **join_chunks(labels))
    save("iot23", parts, audit, began)


# ToN-IoT ----------------------------------------------------------------------------------------------------------
TON = {"ts": "ts", "src_ip": "s", "dst_ip": "r", "dst_port": "port", "proto": "proto", "duration": "duration_s", "src_pkts": "fwd_packets",
       "src_ip_bytes": "fwd_bytes", "dst_pkts": "bwd_packets", "dst_ip_bytes": "bwd_bytes"}


def toniot():
    began, audit = time.time(), {}
    old = pd.read_parquet(OLD / "toniot_flows_20261227/features.parquet").reset_index(names="at")
    old["row"] = old.capture.str.extract(r"_(\d+)\.csv")[0].astype(np.int64) * 100_000_000 + old.uid
    chunks = []
    with zipfile.ZipFile(ROOT / "Data_sets/ToN-IoT-Processed-Network.zip") as z:
        files = sorted((n for n in z.namelist() if n.endswith(".csv")), key=lambda n: int(n.rsplit("_", 1)[1][:-4]))
        for name in files:
            number = int(name.rsplit("_", 1)[1][:-4])
            with z.open(name) as f:
                for raw in pd.read_csv(f, usecols=list(TON), chunksize=500_000, encoding="utf-8-sig", na_values=["-"], keep_default_na=False,
                                       dtype={k: "category" if v in ("s", "r", "proto") else float for k, v in TON.items()}):
                    raw["row"] = number * 100_000_000 + raw.index.to_numpy(np.int64)
                    d = from_zeek(raw.rename(columns=TON))
                    c, _, found = compact(d, d.ts.to_numpy())
                    add(audit, found)
                    chunks.append(c)
            print(name[-12:], round(time.time() - began), flush=True)
    finish_old("toniot", join_chunks(chunks), old, audit, began)


def finish_old(name, c, old, audit, began):
    """The flows of an existing table that are in open groups; `row` links them, `group` proves that the 13 old inputs are the same."""
    order = np.argsort(c["row"])
    row = c["row"][order]
    del c["row"]
    want = np.flatnonzero(is_open(old.group.to_numpy(np.uint64)))
    ask = old.row.to_numpy()[want]
    i = np.minimum(np.searchsorted(row, ask), len(row) - 1)
    hit = row[i] == ask
    audit["old_flows_not_found"] = int((~hit).sum())
    asked, want = order[i[hit]], want[hit]
    got, tested, worst = count(c, asked, 0, SET["recount_flows"])
    audit |= dict(recounted=tested, largest_recount_difference=worst, also_in_old_table=len(want),
                  old_inputs_equal=bool((got["group"] == old.group.to_numpy(np.uint64)[want]).all()) and audit["old_flows_not_found"] <= 0.01 * len(ask))
    save(name, [got | dict(p=old[P].to_numpy(float)[want], row=old["at"].to_numpy()[want])], audit, began)


# 5G-NIDD ----------------------------------------------------------------------------------------------------------
def nidd():
    from src.xids.external import nidd as loader
    began, audit = time.time(), {}
    records = loader.read(ROOT / "Data_sets/5G-NIDD/BTS1_BTS2_fields_preserved.zip")
    flows, _ = loader.join(records)
    capture = (records.Offset.diff() < 0).cumsum().to_numpy()
    begin = loader._seconds(records.StartTime)
    step = (np.diff(begin, prepend=begin[0]) + 1800) % 3600 - 1800
    step[np.r_[True, capture[1:] != capture[:-1]]] = 0
    clock = pd.Series(step).groupby(capture).cumsum().to_numpy() + 1e5  # seconds since the first record of the capture; hour restored
    back = clock - pd.Series(clock).groupby(capture).cummax().to_numpy()
    audit["largest_step_back_s"] = float(-back.min())
    assert audit["largest_step_back_s"] <= 60, audit
    at = flows.first_record.to_numpy()
    proto = flows.Proto.astype(str).str.strip().str.lower()
    d = pd.DataFrame(dict(duration_s=flows.Dur, fwd_packets=flows.SrcPkts, bwd_packets=flows.DstPkts, is_udp=proto.map({"tcp": 0, "udp": 1}).fillna(-1).astype(int),
                          fwd_bytes=flows.SrcBytes - 14 * flows.SrcPkts, bwd_bytes=flows.DstBytes - 14 * flows.DstPkts, row=at, start=clock[at], capture=capture[at],
                          s=hashed(records.SrcAddr.iloc[at].reset_index(drop=True)), r=hashed(records.DstAddr.iloc[at].reset_index(drop=True)),
                          port=hashed(records.Dport.iloc[at].reset_index(drop=True))))
    d = usable(d)
    for side in ("s", "r"):  # captures are separate recordings
        d[side] = np.where(d[side] == 0, np.uint64(0), d[side].to_numpy(np.uint64) ^ (d.capture.to_numpy(np.uint64) * np.uint64(0x9E3779B97F4A7C15)))
    start = d.start.to_numpy() + d.capture.to_numpy() * 86_400.0  # keeps the captures a day apart, so windows never mix
    c, _, found = compact(d, start)
    add(audit, found)
    old = pd.read_parquet(OLD / "nidd_flows_20261225/features.parquet").reset_index(names="at")
    old["row"] = old.first_record
    finish_old("nidd", c, old, audit, began)


# CIC-IDS2017 and UNSW-NB15 ----------------------------------------------------------------------------------------
def read_cic():
    from src.xids.data import cic_time
    names = {"Timestamp": "time", "Protocol": "protocol", "Flow Duration": "duration_s", "Total Fwd Packets": "fwd_packets",
             "Total Backward Packets": "bwd_packets", "Total Length of Fwd Packets": "fp", "Total Length of Bwd Packets": "bp",
             "Fwd Header Length": "fh", "Bwd Header Length": "bh", "Source IP": "s", "Destination IP": "r", "Destination Port": "port"}
    parts = []
    with zipfile.ZipFile(ROOT / "Data_sets/GeneratedLabelledFlows.zip") as z:
        for member in [n for n in z.namelist() if n.endswith(".csv")]:
            d = pd.read_csv(z.open(member), encoding="latin1", low_memory=False, usecols=lambda c: c.strip() in names)
            d.columns = [names[c.strip()] for c in d.columns]
            d = d.dropna(subset=["time"])  # the blank rows
            d["time"] = cic_time(d.time)
            parts.append(d.assign(s=hashed(d.s), r=hashed(d.r), port=hashed(d.port)))
    d = pd.concat(parts, ignore_index=True)
    d["duration_s"] *= 1e-6
    for side, payload, header in (("fwd", "fp", "fh"), ("bwd", "bp", "bh")):
        d[side + "_bytes"] = cic_ip_bytes(d[payload], d[side + "_packets"], d[header], d.protocol)
    return d


def read_unsw():
    columns = {0: "s", 2: "r", 3: "port", 4: "proto", 6: "duration_s", 7: "fwd_bytes", 8: "bwd_bytes", 16: "fwd_packets", 17: "bwd_packets", 28: "time"}
    members = json.loads((ROOT / "results/final_gap_resolution_v9/unsw_members.json").read_text())
    parts = []
    with (ROOT / "Data_sets/UNSW-NB15.zip").open("rb") as f:
        for i in range(1, 5):
            (m,) = [x for x in members if x["verified"] and x["member"].endswith(f"/UNSW-NB15_{i}.csv")]
            f.seek(m["offset"])
            d = pd.read_csv(io.BytesIO(f.read(m["bytes"])), header=None, usecols=list(columns), encoding="utf-8-sig", low_memory=False).rename(columns=columns)
            parts.append(d.assign(s=hashed(d.s), r=hashed(d.r), port=hashed(d.port)))
    d = pd.concat(parts, ignore_index=True)
    d["time"] = pd.to_datetime(d.time, unit="s")
    d["protocol"] = d.proto.str.lower().map({"tcp": 6, "udp": 17}).fillna(0).astype(int)
    for side in ("fwd", "bwd"):
        d[side + "_bytes"] = unsw_ip_bytes(d[side + "_bytes"], d.protocol)
    return d


def two(name):
    """Repeats src.xids.data.build without labels, so that every flow of the existing table is found again."""
    began, audit = time.time(), {}
    d = dict(cic=read_cic, unsw=read_unsw)[name]()
    d["is_udp"] = d.protocol.map({6: 0, 17: 1}).fillna(-1).astype(int)
    d = usable(d)
    d = d[d.time.notna()].reset_index(drop=True)
    d["row"] = np.arange(len(d))
    group = pd.Series(signature(d))
    rank = \
        pd.DataFrame(dict(g=group)).iloc[np.random.default_rng(0).permutation(len(d))].groupby("g").cumcount().reindex(d.index)
    kept = d[(rank < 20).to_numpy()].sort_values("time", kind="stable")
    old = pd.read_parquet(ROOT / f"results/xids/data/{name}.parquet").reset_index(names="at")
    same = len(kept) == len(old) and (kept[P].to_numpy(float) == old[P].to_numpy(float)).all() and (kept.time.to_numpy() == old.time.to_numpy()).all()
    assert same, "the existing table could not be repeated"
    old["row"] = kept.row.to_numpy()
    start = (d.time.to_numpy() - np.datetime64("1970-01-01")) / np.timedelta64(1, "s")
    c, _, found = compact(d, start)
    del d, kept
    add(audit, found)
    finish_old(name, c, old, audit, began)


if __name__ == "__main__":
    {"iot23": iot23, "toniot": toniot, "nidd": nidd, "cic": lambda: two("cic"), "unsw": lambda: two("unsw")}[sys.argv[1]]()

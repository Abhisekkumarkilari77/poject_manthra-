"""Conservative UNSW development alignment with released labelled flow tables."""
import hashlib
import io
import json
import pandas as pd
from scripts.v9_integrity import DATA, OUT, save
from scripts.v9_mapping import keys
from src.proposed.flows import check_flows, UNIFORM, SETTINGS


def annotations(members):
    pieces = []
    with (DATA / "UNSW-NB15.zip").open("rb") as f:
        for i in range(1, 5):
            (m,) = [
                m
                for m in members
                if m["verified"] and m["member"].endswith(f"/UNSW-NB15_{i}.csv")
            ]
            f.seek(m["offset"])
            raw = f.read(m["bytes"])
            if hashlib.sha256(raw).hexdigest() != m["sha256"]:
                raise ValueError("Changed annotation file")
            for a in pd.read_csv(
                io.BytesIO(raw),
                header=None,
                usecols=[0, 1, 2, 3, 4, 28, 29, 48],
                dtype=str,
                chunksize=100000,
                encoding="utf-8-sig",
            ):
                a = a.loc[
                    a[4].isin(["tcp", "udp"])
                    & a[1].str.fullmatch("[0-9]+", na=False)
                    & a[3].str.fullmatch("[0-9]+", na=False)
                    & a[48].isin(["0", "1"])
                ].copy()
                a = a[a[28].astype(int) >= 1424131200]
                if a.empty:
                    continue
                pieces.append(
                    pd.DataFrame(
                        dict(
                            key=keys(
                                a[0], a[1], a[2], a[3], a[4].map({"tcp": 6, "udp": 17})
                            ),
                            start=a[28].astype(int),
                            end=a[29].astype(int),
                            label=a[48].astype("int8"),
                        )
                    )
                )
    return pd.concat(pieces, ignore_index=True)


def events(members):
    (item,) = [m for m in members if m["verified"] and m["member"].endswith("_GT.csv")]
    with (DATA / "UNSW-NB15.zip").open("rb") as f:
        f.seek(item["offset"])
        raw = f.read(item["bytes"])
    if hashlib.sha256(raw).hexdigest() != item["sha256"]:
        raise ValueError("Changed GT file")
    a = pd.read_csv(
        io.BytesIO(raw), usecols=[0, 1, 4, 5, 6, 7, 8], encoding="latin1", dtype=str
    )
    a.columns = ["start", "end", "proto", "src", "sport", "dst", "dport"]
    a = a[
        a.proto.isin(["tcp", "udp"])
        & a.sport.str.fullmatch("[0-9]+", na=False)
        & a.dport.str.fullmatch("[0-9]+", na=False)
    ].copy()
    a["key"] = keys(a.src, a.sport, a.dst, a.dport, a.proto.map({"tcp": 6, "udp": 17}))
    return (
        a[["key", "start", "end"]].astype({"start": int, "end": int}).drop_duplicates()
    )


def run():
    members = json.loads((OUT / "unsw_members.json").read_text())
    ann = annotations(members)
    join = ["key", "start", "end"]
    ann = ann[~ann.duplicated(join, keep=False)]
    ann = ann.merge(
        events(members).assign(event=True), how="left", on=join, validate="one_to_one"
    )
    data = {}
    for p in sorted((OUT / "unsw").glob("*manifest.json")):
        info = json.loads(p.read_text())
        f = pd.read_parquet(info["features_parquet"])
        m = pd.read_parquet(info["meta_parquet"])
        check_flows(f)
        if (
            not m.flow_id.equals(f.flow_id)
            or list(f) != ["flow_id", "first_seen_ms"] + UNIFORM
            or info["settings"] != SETTINGS
            or info["nfstream_version"] != "6.6.0"
            or not f.first_seen_ms.eq(m.bidirectional_first_seen_ms).all()
        ):
            raise ValueError("Invalid feature contract")
        b = pd.DataFrame(
            dict(
                key=keys(m.src_ip, m.src_port, m.dst_ip, m.dst_port, f.protocol),
                start=f.first_seen_ms // 1000,
                end=m.bidirectional_last_seen_ms // 1000,
                flow_id=f.flow_id,
            )
        )
        matched = b[~b.duplicated(join, keep=False)].merge(
            ann, on=join, validate="one_to_one"
        )
        event = matched.event.eq(True)
        out = matched.loc[event.eq(matched.label.eq(1)), ["flow_id", "label"]].copy()
        out["pcap_sha256"] = info["pcap_sha256"]
        out.to_parquet(
            OUT / "unsw" / (info["capture_id"] + "_candidate_labels.parquet"),
            index=False,
        )
        data[info["member"]["member"]] = dict(
            flows=len(f),
            unique_matches=len(matched),
            candidate_labels=len(out),
            attack_without_exact_event=int((~event & matched.label.eq(1)).sum()),
            benign_with_exact_event=int((event & matched.label.eq(0)).sum()),
            attack=int(out.label.sum()),
            benign=int(out.label.eq(0).sum()),
            excluded=len(f) - len(out),
            start=int(b.start.min()),
            end=int(b.end.max()),
        )
    save("unsw_alignment.json", data)


if __name__ == "__main__":
    run()

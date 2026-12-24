"""Independent replay using sorted endpoint pairs and grouped annotation ranges."""
import zipfile
import numpy as np
import pandas as pd
from scripts.v9_integrity import OLD, OUT, DATA, save, digest
from src.data.uniform_ground_truth import CIC_DAY_CSV_MAP
from src.proposed.flows import check_flows, UNIFORM


def keys(a, b, c, d, proto):
    left = a.str.strip() + ":" + b.fillna(0).astype(int).astype(str)
    right = c.str.strip() + ":" + d.fillna(0).astype(int).astype(str)
    flip = left > right
    return (
        left.where(~flip, right)
        + "|"
        + right.where(~flip, left)
        + "|"
        + proto.astype(int).astype(str)
    )


def replay(day, z):
    base = OLD / "extracted/cic"
    f = pd.read_parquet(base / (day + "_features.parquet"))
    m = pd.read_parquet(base / (day + "_meta.parquet"))
    check_flows(f)
    if (
        list(f) != ["flow_id", "first_seen_ms"] + UNIFORM
        or not f.flow_id.equals(m.flow_id)
        or not np.array_equal(f.first_seen_ms, m.bidirectional_first_seen_ms)
    ):
        raise ValueError(day + " feature or identity mismatch")
    parts = []
    for token in CIC_DAY_CSV_MAP[day]:
        (name,) = [p for p in z.namelist() if p.endswith(token)]
        with z.open(name) as stream:
            a = pd.read_csv(
                stream,
                encoding="latin1",
                usecols=lambda c: c.strip()
                in {
                    "Source IP",
                    "Source Port",
                    "Destination IP",
                    "Destination Port",
                    "Protocol",
                    "Label",
                    "Timestamp",
                    "Flow Duration",
                },
                low_memory=False,
            )
        a.columns = a.columns.str.strip()
        a = a.dropna(subset=["Source IP", "Destination IP", "Protocol", "Label"])
        k = keys(
            a["Source IP"],
            a["Source Port"],
            a["Destination IP"],
            a["Destination Port"],
            a.Protocol,
        )
        parts.append(
            pd.DataFrame(
                dict(
                    key=k,
                    y=a.Label.str.strip().str.upper().ne("BENIGN").astype(int),
                    time=pd.to_datetime(
                        a.Timestamp, dayfirst=True, format="mixed", errors="coerce"
                    ),
                    duration=a["Flow Duration"],
                )
            )
        )
    source = pd.concat(parts, ignore_index=True)
    ann = source.groupby("key").agg(
        low=("y", "min"),
        high=("y", "max"),
        n=("y", "size"),
        time=("time", "first"),
        duration=("duration", "first"),
    )
    k = keys(m.src_ip, m.src_port, m.dst_ip, m.dst_port, f.protocol)
    aligned = ann.reindex(k).reset_index(drop=True)
    ok = aligned.low.eq(aligned.high)
    single = ok & aligned.n.eq(1) & ~k.duplicated(False)
    delta = (
        pd.to_datetime(f.first_seen_ms, unit="ms") - aligned.time
    ).dt.total_seconds()
    duration = (f.bidirectional_duration_ms - aligned.duration / 1000).abs()
    # The two observed offsets differ by 12 h. Retain the date, fold the
    # ambiguous AM/PM field, and require a unique annotation and flow.
    conflict = aligned.low < aligned.high
    a = source.loc[source.key.isin(k[conflict])].copy()
    b = pd.DataFrame(
        dict(
            key=k[conflict],
            time=pd.to_datetime(f.first_seen_ms[conflict], unit="ms")
            - pd.Timedelta(hours=3),
            duration_ms=f.bidirectional_duration_ms[conflict],
            flow_id=f.flow_id[conflict],
        )
    )
    match = ["key", "date", "minute"]
    for df in (a, b):
        df["date"] = df.time.dt.normalize()
        df["minute"] = (df.time.dt.hour % 12) * 60 + df.time.dt.minute
    candidate = b[~b.duplicated(match, False)].merge(
        a[~a.duplicated(match, False)], on=match, validate="one_to_one"
    )
    candidate = candidate[
        (candidate.duration_ms - candidate.duration / 1000).abs() <= 1
    ]
    candidate[["flow_id", "y"]].rename(columns={"y": "candidate_only"}).to_parquet(
        OUT / (day + "_conflict_review.parquet"), index=False
    )
    del m, ann, parts, source
    old = pd.read_parquet(OLD / "labeled/cic" / (day + "_labeled.parquet"))
    pd.testing.assert_frame_equal(
        f[ok].reset_index(drop=True), old[f.columns], check_exact=True
    )
    if not old.capture_id.eq(day).all() or not np.array_equal(
        old.label, aligned.low[ok]
    ):
        raise ValueError("Mapping mismatch")
    sample = old.sample(min(18000, len(old)), random_state=42).copy()
    sample["connection"] = pd.util.hash_pandas_object(
        k[ok].reset_index(drop=True), index=False
    ).loc[sample.index]
    sample.to_parquet(OUT / (day + ".parquet"), index=False)
    return dict(
        extracted=len(f),
        replayed=len(old),
        benign=int(old.label.eq(0).sum()),
        attack=int(old.label.sum()),
        absent=int(aligned.low.isna().sum()),
        conflicts=int((aligned.low < aligned.high).sum()),
        conflict_review_only=len(candidate),
        unique_one_to_one=int(single.sum()),
        offset_hours_rounded=delta[single]
        .div(3600)
        .round()
        .value_counts()
        .head()
        .to_dict(),
        duration_difference_over_1s=int((single & duration.gt(1000)).sum()),
        by_protocol=pd.crosstab(f.protocol, ok).to_dict(orient="index"),
        median_packets_kept=float(f.bidirectional_packets[ok].median()),
        median_packets_excluded=float(f.bidirectional_packets[~ok].median()),
    )


def run():
    result = {}
    with zipfile.ZipFile(DATA / "GeneratedLabelledFlows.zip") as z:
        for day in CIC_DAY_CSV_MAP:
            result[day] = replay(day, z)
            save("GROUND_TRUTH_MAPPING_AUDIT.json", result)
            print(day, result[day]["replayed"], flush=True)


if __name__ == "__main__":
    run()

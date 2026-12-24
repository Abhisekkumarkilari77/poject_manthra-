"""Separate uniform PCAP and exploratory CSV inputs for the Gap 1 classifiers."""
import json
from importlib.metadata import version
import numpy as np
import pandas as pd
from src.hybrid.data import ROOT, digest, load, checked
from src.features.scale_free_features import ratios

FAMILIES = {"cic": "CIC-IDS2017", "unsw": "UNSW-NB15", "ton": "ToN-IoT"}
SETTINGS = dict(
    idle_timeout=30,
    active_timeout=120,
    accounting_mode=1,
    statistical_analysis=True,
    n_dissections=0,
    n_meters=1,
)
UNIFORM = ["protocol", "bidirectional_syn_packets"] + [
    f"{direction}_{name}"
    for direction in ("bidirectional", "src2dst", "dst2src")
    for name in (
        "duration_ms",
        "packets",
        "bytes",
        "min_ps",
        "mean_ps",
        "stddev_ps",
        "max_ps",
        "min_piat_ms",
        "mean_piat_ms",
        "stddev_piat_ms",
        "max_piat_ms",
    )
]


def uniform_files(root):
    return {
        role: sorted(
            p
            for p in (root / family).rglob("*")
            if p.is_file() and p.suffix.lower() in (".pcap", ".pcapng", ".cap")
        )
        for role, family in FAMILIES.items()
    }


def extract(capture, cache, key=None):
    from nfstream import NFStreamer

    key = key or digest(capture)
    info = dict(
        pcap_sha256=key,
        nfstream=version("nfstream"),
        settings=SETTINGS,
        features=UNIFORM,
    )
    path = cache / (key + ".parquet")
    meta = path.with_suffix(".json")
    if (
        path.exists()
        and meta.exists()
        and json.loads(meta.read_text()) == dict(info, sha256=digest(path))
    ):
        frame = pd.read_parquet(path)
        check_flows(frame)
        return frame
    rows = []
    for flow in NFStreamer(source=str(capture), **SETTINGS):
        rows.append(
            [flow.id, flow.bidirectional_first_seen_ms]
            + [getattr(flow, k) for k in UNIFORM]
        )
    frame = pd.DataFrame(rows, columns=["flow_id", "first_seen_ms"] + UNIFORM)
    check_flows(frame)
    frame.to_parquet(path, index=False)
    meta.write_text(json.dumps(dict(info, sha256=digest(path)), indent=2))
    return frame


def check_flows(frame):
    if frame.empty or frame.flow_id.duplicated().any():
        raise ValueError("Missing flows or nonunique flow IDs")
    values = frame[UNIFORM].to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid uniform values")
    for name in ("packets", "bytes"):
        if not (
            frame["bidirectional_" + name]
            == frame["src2dst_" + name] + frame["dst2src_" + name]
        ).all():
            raise ValueError("Inconsistent directional totals")


def join_labels(frame, labels, sha):
    keys = ["flow_id", "first_seen_ms"]
    if not set(keys + ["pcap_sha256", "label"]).issubset(labels):
        raise ValueError("Expected flow_id, first_seen_ms, pcap_sha256 and label")
    if not labels.pcap_sha256.eq(sha).all() or len(labels) != len(frame):
        raise ValueError("Label file does not cover this capture")
    data = frame.merge(
        labels[keys + ["label"]], on=keys, validate="one_to_one", how="left"
    )
    if not data.label.isin([0, 1]).all():
        raise ValueError("Missing or ambiguous flow labels")
    return data.label.to_numpy(np.int8)


def capture_split(groups, labels, seed):
    """Reserve whole captures and require both classes in each fitting split."""
    keys, inv = np.unique(groups, return_inverse=True)
    if len(keys) < 4:
        raise ValueError("Need at least four independent source captures")
    # Reserve one capture per partition even when 10% rounds down to zero.
    sizes = np.maximum(1, np.rint(len(keys) * np.array([0.1, 0.1, 0.2])).astype(int))
    cuts = np.cumsum([len(keys) - sizes.sum(), *sizes[:2]])
    rng = np.random.default_rng(seed)
    support = np.zeros((len(keys), 2), dtype=bool)
    support[inv, labels.astype(int)] = True
    for _ in range(256):
        parts = np.split(rng.permutation(len(keys)), cuts)
        if all(support[idx].any(axis=0).all() for idx in parts[:3]):
            return tuple(np.flatnonzero(np.isin(inv, idx)) for idx in parts)
    raise ValueError(
        "No capture split with class support in training, calibration and validation"
    )


def uniform_data(root, out):
    files = uniform_files(root)
    audit = dict(
        contract="F_UNIFORM_V1",
        settings=SETTINGS,
        features=UNIFORM,
        captures={k: len(v) for k, v in files.items()},
        gate_a=all(files.values()),
        gate_b=False,
        inputs=[],
    )
    report = out / "uniform_audit.json"
    report.write_text(json.dumps(audit, indent=2))
    if not audit["gate_a"]:
        raise ValueError("Missing unpacked captures. See " + str(report))
    cache = out / "features"
    cache.mkdir(exist_ok=True)
    seen = set()
    datasets = {}
    for role, paths in files.items():
        parts = []
        for capture in paths:
            key = digest(capture)
            if key in seen:
                raise ValueError("Repeated capture")
            seen.add(key)
            df = extract(capture, cache, key)
            sidecar = capture.with_suffix(capture.suffix + ".labels.csv")
            if not sidecar.is_file():
                raise ValueError(f"Missing verified flow labels at {sidecar}")
            y = join_labels(df, pd.read_csv(sidecar), key)
            audit["inputs"].append(
                dict(
                    capture=capture.relative_to(root).as_posix(),
                    pcap_sha256=key,
                    label_sha256=digest(sidecar),
                    flows=len(y),
                )
            )
            p = df.protocol.map({6: 0, 17: 1, 1: 2, 58: 2}).fillna(3).to_numpy(int)
            x = df[UNIFORM].to_numpy(np.float64)
            parts.append(
                (
                    x,
                    p,
                    y,
                    np.full(len(y), len(parts)),
                    df.bidirectional_duration_ms.to_numpy(),
                )
            )
        datasets[role] = tuple(np.concatenate(col) for col in zip(*parts))
    audit.update(gate_b=True, nfstream=version("nfstream"), capture_hashes=sorted(seen))
    report.write_text(json.dumps(audit, indent=2))
    return datasets


def csv_data():
    datasets = {}
    for role in ("cic", "unsw_src", "unsw_tgt", "ton"):
        cohort = load(role)
        raw = cohort.raw
        p = np.minimum(raw[:, 3].astype(int), 3)
        # Preserve the audited F6 primitives and recompute scale-free projections.
        x = np.column_stack(
            [
                np.log1p(raw[:, :3]),
                ratios(raw[:, 1:3])[:, [0, 3, 4]],
                raw[:, 2] == 0,
                raw[:, 1] == 0,
                p[:, None] == np.arange(4),
            ]
        )
        groups = pd.util.hash_pandas_object(
            pd.DataFrame(raw[:, :3]), index=False
        ).to_numpy()
        y = np.load(checked(role, "labels"), mmap_mode="r")[cohort.rows]
        datasets[role] = (x.astype(np.float32), p, y, groups, raw[:, 0])
    return datasets

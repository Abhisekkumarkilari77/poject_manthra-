"""Semantic cross-dataset feature mapping and compatibility checks (Phases 4 & 8)."""

import numpy as np
import pandas as pd
import yaml
from scipy.stats import ks_2samp

USABLE = {"equivalent", "transformable"}
DERIVED_FEATURES = (
    "total_packets",
    "total_bytes",
    "packet_rate",
    "byte_rate",
    "fwd_bwd_pkt_ratio",
    "packet_asymmetry",
    "forward_packet_ratio",
    "backward_packet_ratio",
    "log_duration",
    "log_total_packets",
)
EXTENDED_DERIVED_FEATURES = (
    "packet_asymmetry",
    "forward_packet_ratio",
    "backward_packet_ratio",
    "log_duration",
    "log_total_packets",
)


def load_mapping(path: str = "configs/feature_mapping.yaml") -> dict:
    """Load semantic feature mapping YAML."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_common_features(
    mapping: dict, datasets: list[str], allow_unverified: bool = False
) -> list[str]:
    """Return ordered common features, enforcing an exact pair contract when present."""
    if len(set(datasets)) == 2:
        contracts = mapping.get("pair_specific_contracts", {})
        for contract in contracts.values():
            if set(contract["datasets"]) != set(datasets):
                continue
            features = list(contract["features"])
            unknown = [feature for feature in features if feature not in mapping["common_features"]]
            if unknown:
                raise ValueError(f"Pair contract references unknown features: {unknown}")
            unusable = [
                feature
                for feature in features
                if not all(
                    mapping["common_features"][feature]["status"][dataset] in USABLE
                    for dataset in datasets
                )
            ]
            if unusable:
                raise ValueError(
                    f"Pair contract includes features without verified status: {unusable}"
                )
            return features

    allowed = USABLE | ({"needs_verification"} if allow_unverified else set())
    keep = []
    for f, spec in mapping["common_features"].items():
        if all(spec["status"][d] in allowed for d in datasets):
            keep.append(f)
    return keep


def harmonised_feature_columns(
    features: list[str], feature_set: str = "legacy"
) -> list[str]:
    """Return base and derived columns produced by ``harmonise`` for these inputs."""
    if feature_set not in {"legacy", "extended"}:
        raise ValueError(f"Unknown derived feature set: {feature_set}")

    columns = list(features)
    available = set(features)
    if {"fwd_packets", "bwd_packets"} <= available:
        columns.append("total_packets")
    if {"fwd_bytes", "bwd_bytes"} <= available:
        columns.append("total_bytes")
    if {"total_packets", "flow_duration_s"} <= set(columns):
        columns.append("packet_rate")
    if {"total_bytes", "flow_duration_s"} <= set(columns):
        columns.append("byte_rate")
    if {"fwd_packets", "bwd_packets"} <= available:
        columns.append("fwd_bwd_pkt_ratio")

    if feature_set == "extended":
        if {"fwd_packets", "bwd_packets"} <= available:
            columns.extend(
                [
                    "packet_asymmetry",
                    "forward_packet_ratio",
                    "backward_packet_ratio",
                    "log_total_packets",
                ]
            )
        if "flow_duration_s" in available:
            columns.append("log_duration")
    return columns


def required_raw_columns(mapping: dict, ds: str, features: list[str]) -> list[str]:
    """Return exact raw CSV columns needed for dataset `ds` given selected features."""
    cols = [mapping["label_mapping"][ds]["column"]]
    for f in features:
        cols.append(mapping["common_features"][f]["columns"][ds])
    return list(dict.fromkeys(cols))


def harmonise(
    df: pd.DataFrame,
    ds: str,
    mapping: dict,
    features: list[str],
    feature_set: str = "legacy",
) -> pd.DataFrame:
    """Map raw dataset `df` into the common feature frame with identical derived formulas."""
    if feature_set not in {"legacy", "extended"}:
        raise ValueError(f"Unknown derived feature set: {feature_set}")

    out = {}
    for f in features:
        spec = mapping["common_features"][f]
        col = spec["columns"][ds]
        if col not in df.columns:
            raise KeyError(f"Expected column '{col}' for feature '{f}' in dataset '{ds}'.")
        s = df[col]
        if "value_map" in spec:
            vmap = spec["value_map"][ds]
            if s.dtype == object:
                s_norm = s.astype(str).str.strip().str.lower()
                vmap_norm = {str(k).strip().lower(): v for k, v in vmap.items()}
                s = s_norm.map(vmap_norm)
            else:
                s = s.map(vmap)
            out[f] = s.fillna("other").astype(str)
        else:
            scale = float(spec.get("scale", {}).get(ds, 1.0))
            out[f] = (pd.to_numeric(s, errors="coerce") * scale).astype(np.float32)

    X = pd.DataFrame(out, index=df.index)
    num_cols = X.select_dtypes(include=[np.number]).columns
    if len(num_cols):
        X[num_cols] = X[num_cols].replace([np.inf, -np.inf], np.nan)

    # Derived features: identical formulas across every dataset
    if {"fwd_packets", "bwd_packets"} <= set(X.columns):
        X["total_packets"] = (X["fwd_packets"] + X["bwd_packets"]).astype(np.float32)
    if {"fwd_bytes", "bwd_bytes"} <= set(X.columns):
        X["total_bytes"] = (X["fwd_bytes"] + X["bwd_bytes"]).astype(np.float32)
    if {"total_packets", "flow_duration_s"} <= set(X.columns):
        X["packet_rate"] = (
            X["total_packets"] / X["flow_duration_s"].clip(lower=1e-6)
        ).astype(np.float32)
    if {"total_bytes", "flow_duration_s"} <= set(X.columns):
        X["byte_rate"] = (
            X["total_bytes"] / X["flow_duration_s"].clip(lower=1e-6)
        ).astype(np.float32)
    if {"fwd_packets", "bwd_packets"} <= set(X.columns):
        X["fwd_bwd_pkt_ratio"] = (
            X["fwd_packets"] / (X["bwd_packets"] + 1.0)
        ).astype(np.float32)
    if feature_set == "extended":
        if {"fwd_packets", "bwd_packets"} <= set(X.columns):
            total = X["total_packets"]
            nonzero_total = total.where(total != 0)
            X["packet_asymmetry"] = (
                X["fwd_packets"] - X["bwd_packets"]
            ).astype(np.float32)
            X["forward_packet_ratio"] = (
                X["fwd_packets"] / nonzero_total
            ).astype(np.float32)
            X["backward_packet_ratio"] = (
                X["bwd_packets"] / nonzero_total
            ).astype(np.float32)
            X["log_total_packets"] = np.log1p(
                total.clip(lower=0)
            ).astype(np.float32)
        if "flow_duration_s" in X.columns:
            X["log_duration"] = np.log1p(
                X["flow_duration_s"].clip(lower=0)
            ).astype(np.float32)

    num_cols = X.select_dtypes(include=[np.number]).columns
    if len(num_cols):
        X[num_cols] = X[num_cols].replace([np.inf, -np.inf], np.nan)
    return X


def make_labels(df: pd.DataFrame, ds: str, mapping: dict) -> np.ndarray:
    """Convert dataset-specific labels to binary array (0=Benign, 1=Attack)."""
    m = mapping["label_mapping"][ds]
    col = df[m["column"]]
    benign_set = {str(v).strip().lower() for v in m["benign_values"]}
    is_benign = col.astype(str).str.strip().str.lower().isin(benign_set)
    return (~is_benign).astype(np.int64).to_numpy()


def compat_report(harm: dict[str, pd.DataFrame], features: list[str]) -> pd.DataFrame:
    """Compute pairwise semantic/scale sanity statistics across harmonised datasets (features only)."""

    def population_stability_index(source: pd.Series, target: pd.Series) -> float:
        edges = np.unique(np.quantile(source, np.linspace(0.0, 1.0, 11)))
        if len(edges) < 2:
            edges = np.array([-np.inf, np.inf])
        else:
            edges[0], edges[-1] = -np.inf, np.inf
        source_counts = np.histogram(source, bins=edges)[0].astype(float)
        target_counts = np.histogram(target, bins=edges)[0].astype(float)
        source_pct = np.clip(source_counts / max(source_counts.sum(), 1), 1e-6, None)
        target_pct = np.clip(target_counts / max(target_counts.sum(), 1), 1e-6, None)
        return float(np.sum((target_pct - source_pct) * np.log(target_pct / source_pct)))

    ds_keys = list(harm.keys())
    pairs = [(ds_keys[i], ds_keys[j]) for i in range(len(ds_keys)) for j in range(i + 1, len(ds_keys))]
    rows = []
    for f in features:
        if f == "protocol":
            continue
        for a, b in pairs:
            if f not in harm[a].columns or f not in harm[b].columns:
                continue
            qa = harm[a][f].dropna()
            qb = harm[b][f].dropna()
            if len(qa) == 0 or len(qb) == 0:
                continue
            sa = qa.sample(min(5000, len(qa)), random_state=0)
            sb = qb.sample(min(5000, len(qb)), random_state=0)
            med_a, med_b = float(qa.median()), float(qb.median())
            rows.append(
                {
                    "feature": f,
                    "pair": f"{a}-{b}",
                    "count_a": int(len(qa)),
                    "count_b": int(len(qb)),
                    "mean_a": float(qa.mean()),
                    "mean_b": float(qb.mean()),
                    "std_a": float(qa.std(ddof=0)),
                    "std_b": float(qb.std(ddof=0)),
                    "median_a": med_a,
                    "median_b": med_b,
                    "q25_a": float(qa.quantile(0.25)),
                    "q25_b": float(qb.quantile(0.25)),
                    "q75_a": float(qa.quantile(0.75)),
                    "q75_b": float(qb.quantile(0.75)),
                    "iqr_a": float(qa.quantile(0.75) - qa.quantile(0.25)),
                    "iqr_b": float(qb.quantile(0.75) - qb.quantile(0.25)),
                    "median_ratio": med_a / med_b if med_a > 0 and med_b > 0 else np.nan,
                    "ks": float(ks_2samp(sa, sb).statistic),
                    "psi": population_stability_index(qa, qb),
                    "min_a": float(qa.min()),
                    "min_b": float(qb.min()),
                    "max_a": float(qa.max()),
                    "max_b": float(qb.max()),
                }
            )
    return pd.DataFrame(rows)

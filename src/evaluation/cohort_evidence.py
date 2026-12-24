"""Measurements bound to the actual harmonised source and target samples."""

import hashlib
import json

import numpy as np
import pandas as pd

from src.data.feature_mapping import compat_report, harmonised_feature_columns, resolve_common_features


def feature_log(values):
    """Serialize a copy of a scored record. Preserve discrepancies for audit."""
    raw = {k: None if pd.isna(v) else v.item() if isinstance(v, np.generic) else v
           for k, v in values.items()}
    record = raw.copy()
    if {"flow_duration_s", "fwd_packets", "bwd_packets"} <= record.keys():
        fwd, bwd, duration = (float(raw[k]) for k in
                              ("fwd_packets", "bwd_packets", "flow_duration_s"))
        record.update(total_packets=fwd + bwd,
                      packet_rate=(fwd + bwd) / max(duration, 1e-6),
                      fwd_bwd_pkt_ratio=fwd / (bwd + 1.0))
    return json.dumps(record, allow_nan=False)


def identity_errors(frame):
    """Count inconsistent stored rows, without altering any measurement."""
    errors = 0
    for payload in frame["modified_features"]:
        try:
            raw = json.loads(payload)
            expected = json.loads(feature_log(raw))
            columns = ("total_packets", "packet_rate", "fwd_bwd_pkt_ratio")
            if not all(np.isfinite(raw[k]) and np.isclose(raw[k], expected[k], rtol=1e-5)
                       for k in columns):
                errors += 1
        except (ValueError, TypeError, KeyError, AttributeError, ZeroDivisionError):
            errors += 1
    return errors


def sample_digest(frame, labels):
    if len(frame) != len(labels):
        raise ValueError("Sample and labels disagree")
    digest = hashlib.sha256(json.dumps(list(frame.columns)).encode())
    digest.update(pd.util.hash_pandas_object(frame, index=False).values.tobytes())
    digest.update(np.asarray(labels, dtype="<i8").tobytes())
    return digest.hexdigest()


def feature_reports(source, target, manifest, mapping):
    src, tgt = manifest["source"], manifest["target"]
    columns = list(source.columns)
    expected = harmonised_feature_columns(resolve_common_features(mapping, [src, tgt]))
    if (set((src, tgt)) != {"cic", "unsw"} or columns != expected
            or len(columns) != 6 or list(target.columns) != columns):
        raise ValueError("Expected the frozen CIC/UNSW six-feature mapping")
    common = {k: manifest[k] for k in ("experiment", "seed", "source", "target")}
    for role, ds, frame in (("source", src, source), ("target", tgt, target)):
        members = frame.attrs.get("source_member_counts", {})
        if not members or sum(members.values()) != len(frame):
            raise ValueError(f"Missing or incomplete member counts for {ds}")
        common[role + "_members"] = json.dumps(members, sort_keys=True)
        common[role + "_archive_sha256"] = manifest["archive_hashes"][ds]["sha256"]
        common[role + "_rows"] = len(frame)
    stats = compat_report({src: source, tgt: target}, columns)
    if set(stats.feature) != set(columns):
        raise ValueError("Missing harmonised measurements")
    compatibility, shift = [], []
    for row in stats.to_dict("records"):
        name = row["feature"]
        spec = mapping["common_features"].get(name)
        fields = {**common, **row}
        if spec:
            fields["unit"] = spec["unit"]
            for side, ds in (("source", src), ("target", tgt)):
                fields[side + "_column"] = spec["columns"][ds]
                fields[side + "_scale"] = float(spec.get("scale", {}).get(ds, 1))
                fields[side + "_status"] = spec["status"][ds]
        else:
            fields["unit"] = mapping["derived_metadata"].get(name, {}).get("unit", "ratio")
            fields["formula"] = mapping["derived"][name]
        compatibility.append(fields)
        shift.append({**common, **row, "ks_sample_cap": 5000, "ks_seed": 0})
    return compatibility, shift


def check_shap_lineage(summary, pairs):
    if not {"pair_id"} <= set(pairs) or "n_matched_pairs" not in summary:
        raise ValueError("Missing SHAP pair IDs or counts")
    keys = ["experiment", "seed"]
    ids = ["run_id", "model_hash", "feature_mapping_hash", "shap_config_hash", "data_mode"]
    conditions = keys + ["condition"]
    for frame in (summary, pairs):
        if (not set(conditions + ids) <= set(frame)
                or frame[conditions + ids].isna().any().any()
                or (frame.groupby(keys)[ids].nunique() != 1).any().any()
                or frame.feature_mapping_hash.nunique() != 1):
            raise ValueError("Mixed or missing SHAP lineage")
    if summary.duplicated(conditions).any() or pairs.duplicated(conditions + ["pair_id"]).any():
        raise ValueError("Duplicate SHAP condition or pair")
    counts = summary["n_matched_pairs"]
    if counts.isna().any() or (counts < 0).any() or (counts % 1 != 0).any():
        raise ValueError("Invalid SHAP pair counts")
    if "condition_status" in summary:
        empty = summary.condition_status.eq("not_run")
        metrics = ["fidelity_gap", "stability_overlap", "stability_cosine",
                   "stability_spearman", "consistency_cosine"]
        if counts[empty].ne(0).any() or summary.loc[empty, metrics].notna().any().any():
            raise ValueError("Unmeasured SHAP conditions cannot contain observations")
    measured = pairs.groupby(conditions + ids).size().sort_index()
    reported = summary.set_index(conditions + ids).n_matched_pairs.sort_index()
    if not reported[reported != 0].astype("int64").equals(measured):
        raise ValueError("SHAP pair counts or identities disagree")

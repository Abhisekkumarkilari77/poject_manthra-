"""Read pinned cohorts without opening label files during feature processing."""
import hashlib
import json
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pandas as pd
from src.features.scale_free_features import protocol_codes, ratios

ROOT = Path(__file__).resolve().parents[2]
SPEC = json.loads((ROOT / "configs/hybrid/cohorts.json").read_text())
PAIRS = {
    "E1": ("cic", "unsw_tgt"),
    "E2": ("cic", "ton"),
    "E3": ("unsw_src", "cic"),
    "E4": ("unsw_src", "ton"),
    "E5": ("ton", "cic"),
    "E6": ("ton", "unsw_tgt"),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(role, kind):
    relative, expected = SPEC[role][kind]
    path = ROOT / relative
    if digest(path) != expected:
        raise ValueError(f"Input checksum mismatch for {relative}")
    return path


@dataclass
class Cohort:
    raw: np.ndarray
    groups: np.ndarray
    rows: np.ndarray
    audit: dict


def load(role):
    df = pd.read_parquet(checked(role, "matrix"))
    a = pd.read_parquet(checked(role, "alignment"))
    x = df[["flow_duration_s", "fwd_packets", "bwd_packets"]].to_numpy(float)
    if not np.array_equal(
        x, np.load(checked(role, "reference"))[:, :3]
    ) or not np.array_equal(a.cache_position, np.arange(len(x))):
        raise ValueError("Primitive mismatch or protocol misalignment")
    if not np.isfinite(x).all() or (x[:, 1:] < 0).any():
        raise ValueError("Invalid traffic measurements")
    rows = np.flatnonzero(x[:, 0] >= 0)
    x = x[rows]
    a = a.iloc[rows]
    p = protocol_codes(a.protocol if role == "cic" else a.proto)
    raw = np.column_stack((x, p))
    if role == "cic":
        groups = a.member.str.split("-").str[0].to_numpy()
        strategy = "capture day"
    elif role == "ton":
        groups = a.member.to_numpy()
        strategy = "network file"
    else:
        groups = pd.util.hash_pandas_object(pd.DataFrame(raw), index=False).to_numpy()
        strategy = "duplicate primitive and protocol signature"
    pair = x[:, 1:]
    r = ratios(pair)
    if not np.allclose(r, ratios(pair * 10)) or not np.allclose(
        r[:, 4:], ratios(pair[:, ::-1])[:, 4:]
    ):
        raise ValueError("Ratio invariance failed")
    audit = dict(
        role=role,
        rows=len(rows),
        excluded_negative_duration=len(df) - len(rows),
        zero_total=int((pair.sum(1) == 0).sum()),
        missing_protocol=int((p == 4).sum()),
        other_protocol=int((p == 3).sum()),
        grouping=strategy,
        groups=len(np.unique(groups)),
        ratio_columns=r.shape[1],
        ratio_rank=int(np.linalg.matrix_rank(r)),
        scaling=True,
        reversal=True,
        session_verified=False,
        byte_verified=False,
    )
    return Cohort(raw, groups, rows, audit)


def split(groups, seed, source=True):
    """Allocate whole groups. Never consult labels, even for adaptation."""
    keys, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    rng = np.random.default_rng(seed)
    weights = np.array([0.6, 0.1, 0.1, 0.2] if source else [0.5, 0.5])
    if len(keys) < len(weights):
        raise ValueError("Too few independent groups")
    order = rng.permutation(len(keys))
    if source and "Monday" in keys.tolist() and len(keys) == 5:
        # Monday is benign-only. Keep it for a frozen FPR check.
        order = np.r_[order[keys[order] != "Monday"], np.flatnonzero(keys == "Monday")]
        assigned = np.empty(5, int)
        assigned[order] = [0, 0, 1, 2, 3]
    else:
        # Randomized whole-group allocation to the largest remaining deficit.
        assigned = np.empty(len(keys), int)
        remaining = weights * len(groups)
        for k in order:
            i = remaining.argmax()
            assigned[k] = i
            remaining[i] -= counts[k]
    parts = tuple(np.flatnonzero(assigned[inv] == i) for i in range(len(weights)))
    if any(len(i) == 0 for i in parts):
        raise ValueError("Empty partition")
    return parts


def labels(role, cohort, indices):
    y = np.load(checked(role, "labels"), mmap_mode="r")[cohort.rows[indices]]
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid binary labels")
    return y.astype(int)

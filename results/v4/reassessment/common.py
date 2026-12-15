"""Shared contracts for the retrospective V4 replay."""
from pathlib import Path
import sys, os, json, hashlib

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
V3 = ROOT / "results/v3"
G1 = V3 / "gap1"
TABLES = OUT / "tables"
FIG = OUT / "figures"
MAN = OUT / "manifests"
CACHE = OUT / "cache"
MASKS = OUT / "masks"
for directory in (TABLES, FIG, MAN, CACHE, MASKS):
    directory.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(ROOT), str(V3), str(V3 / "gap3")]
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["JOBLIB_MULTIPROCESSING"] = "0"
os.environ["MPLCONFIGDIR"] = str(CACHE / "matplotlib")
import numpy as np
import pandas as pd
import yaml

P = yaml.safe_load((OUT / "protocol.yaml").read_text(encoding="utf-8"))
RUNS = {(e, s) for e in P["directions"] for s in P["seeds"]}
KEY = ["experiment", "seed"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def table(name, rows):
    frame = pd.DataFrame(rows)
    frame.to_csv(TABLES / (name + ".csv"), index=False, lineterminator="\n")
    return frame


def read(name):
    return pd.read_csv(TABLES / (name + ".csv"))


def indexed(df, keys=KEY):
    require(not df.duplicated(keys).any(), f"Duplicate keys in {keys}")
    return df.set_index(keys).sort_index()


def complete(df):
    require(set(indexed(df).index) == RUNS, "Expected the complete 18-run grid")
    return df


def compare(actual, path, keys, cols=None):
    a = indexed(actual, keys)
    b = indexed(pd.read_csv(path), keys)
    require(a.index.equals(b.index), f"Key mismatch {path}")
    for col in cols or b.columns:
        ok = np.isclose(a[col], b[col], rtol=0, atol=1e-10, equal_nan=True)
        if not ok.all():
            idx = a.index[np.flatnonzero(~ok)[0]]
            raise ValueError(
                f"{path.name} {idx} {col}: {a.loc[idx,col]} vs {b.loc[idx,col]}"
            )


def valid_source(role):
    require(role == "source_val", "Fitting requires the source selection partition")


def runid(e, s):
    return f"{e}_s{s}"


def cached(r):
    file = CACHE / (runid(r.experiment, r.seed) + ".npz")
    require(sha(file) == r.cache_sha256, f"Changed replay data {file}")
    with np.load(file, allow_pickle=False) as d:
        return {key: d[key] for key in d.files}


def groups(x, rounded=True):
    if rounded:
        x = x.astype(np.float64).round(6)
    return pd.util.hash_pandas_object(x, index=False).to_numpy(np.uint64)


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()

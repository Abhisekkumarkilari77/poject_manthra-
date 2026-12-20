"""Shared read-only loader for all 18 200-tree runs (E1-E6 x seeds 11, 22, 42)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.preprocessing import build_source_four_way  # noqa: E402
from src.defense.constraints import ConstraintValidator  # noqa: E402
from src.defense.uncertainty import uncertainty  # noqa: E402
from src.evaluation.replay import load_bundle, sealed_runs  # noqa: E402
from src.qacs import QACSConfig, QACSIDS  # noqa: E402
from src.utils.leakage import DataSplit, FrozenPipeline  # noqa: E402

ALL_EXPS = ("E1", "E2", "E3", "E4", "E5", "E6")
SEEDS = (11, 22, 42)
FEATURES_6 = [
    "flow_duration_s",
    "fwd_packets",
    "bwd_packets",
    "total_packets",
    "packet_rate",
    "fwd_bwd_pkt_ratio",
]
G1_DIRECTIONS = {
    "E2": ("cic", "ton"),
    "E4": ("unsw", "ton"),
    "E5": ("ton", "cic"),
    "E6": ("ton", "unsw"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_protected_files() -> dict:
    protected = {}
    for top in ("src", "scripts", "configs", "docs", "models", "tests"):
        base = ROOT / top
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                protected[p.relative_to(ROOT).as_posix()] = {
                    "size": p.stat().st_size,
                    "sha256": sha256_file(p),
                }
    return protected


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    m = len(p_values)
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p_values)
    p_sorted = np.asarray(p_values, dtype=np.float64)[order]
    adj_sorted = np.minimum(1.0, np.maximum.accumulate(p_sorted * (m - np.arange(m))))
    out = np.empty(m, dtype=np.float64)
    out[order] = adj_sorted
    return out


def _load_g1_cache() -> dict[str, tuple[pd.DataFrame, np.ndarray]]:
    cache_dir = ROOT / "results/v3/gap1/cache"
    out = {}
    for key in ("cic", "unsw_src", "unsw_tgt", "ton"):
        out[key] = (
            pd.read_parquet(cache_dir / f"{key}.parquet")[FEATURES_6],
            np.load(cache_dir / f"{key}_y.npy"),
        )
    return out


def iter_all_18_bundles():
    """Yield (exp, src_name, tgt_name, seed, bundle_dict, test_split) for all 18 runs."""
    sealed = sealed_runs(ROOT)
    g1_cache = None
    validator = ConstraintValidator(str(ROOT / "configs/constraints.yaml"))

    for exp in ALL_EXPS:
        for seed in SEEDS:
            if exp in ("E1", "E3"):
                m = sealed[(exp, seed)]
                bundle, test = load_bundle(m, ROOT)
                run_dir = ROOT / m["run_directory"]
                cal_idx = np.load(next((run_dir / "processed").glob("*_4way_cal_idx.npy")), allow_pickle=False)
                with np.load(run_dir / "evaluation_inputs.npz", allow_pickle=False) as inp:
                    src_df = pd.DataFrame(inp["source"], columns=inp["columns"].tolist())
                    ys = inp["source_labels"]
                cal_raw = src_df.iloc[cal_idx].reset_index(drop=True)
                bundle["s_cal"] = DataSplit("cal", "source_calibration", bundle["system"].pre.transform(cal_raw), ys[cal_idx], cal_raw)
                yield exp, m["source"], m["target"], seed, bundle, test
            else:
                if g1_cache is None:
                    g1_cache = _load_g1_cache()
                src_name, tgt_name = G1_DIRECTIONS[exp]
                src_key = "unsw_src" if src_name == "unsw" else src_name
                tgt_key = "unsw_tgt" if tgt_name == "unsw" else tgt_name
                X_src, y_src = g1_cache[src_key]
                X_tgt, y_tgt = g1_cache[tgt_key]

                model_dir = ROOT / f"results/v3/gap1/runs/{exp}_s{seed}/model"
                pre = FrozenPipeline(joblib.load(model_dir / "preprocessor.joblib")).freeze()
                rf = joblib.load(model_dir / "rf.joblib")
                cal = joblib.load(model_dir / "calibrator.joblib")
                dom = joblib.load(model_dir / "domain_ref.joblib")
                rcfg = json.loads((model_dir / "risk_config.json").read_text(encoding="utf-8"))
                cfg = QACSConfig(**rcfg)
                system = QACSIDS(pre, rf, cal, uncertainty, dom, validator, cfg)

                _, s_train, s_cal, s_sel, s_fval = build_source_four_way(
                    X_src, y_src, FEATURES_6, [], seed=seed, train_size=0.6, cal_size=0.1, sel_size=0.1
                )
                test = DataSplit(tgt_name, "target_test", pre.transform(X_tgt), y_tgt, X_tgt)
                bundle = {"system": system, "s_train": s_train, "s_cal": s_cal,
                          "s_val": s_sel, "s_fval": s_fval}
                yield exp, src_name, tgt_name, seed, bundle, test

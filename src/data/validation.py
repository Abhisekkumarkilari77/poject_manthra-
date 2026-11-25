"""Dataset quality checks and class-distribution plotting (Phase 3)."""

import json
import pathlib
import numpy as np
import pandas as pd


def run_quality_checks(
    df: pd.DataFrame,
    label_col: str,
    name: str,
    out_dir: str | pathlib.Path = "results/reports/quality_reports",
) -> dict:
    """Run the 8 mandatory Phase-3 quality checks and write JSON report."""
    num = df.select_dtypes(include=np.number)
    feature_ranges = {}
    for c in num.columns:
        s = num[c].replace([np.inf, -np.inf], np.nan)
        feature_ranges[c] = [
            float(s.min()) if s.notna().any() else None,
            float(s.max()) if s.notna().any() else None,
        ]

    neg_nonneg = {
        c: int((num[c] < 0).sum())
        for c in num.columns
        if any(k in c.lower() for k in ("dur", "pkt", "packet", "byte", "len"))
        and (num[c] < 0).any()
    }

    suspicious = [
        c
        for c in df.columns
        if any(
            k in c.lower()
            for k in (
                "flow id",
                "flow_id",
                "timestamp",
                "src ip",
                "dst ip",
                "source ip",
                "destination ip",
                "srcip",
                "dstip",
                "src_ip",
                "dst_ip",
                "attack_cat",
                "attack cat",
                "label",
                "type",
            )
        )
        and c != label_col
    ]

    rep = {
        "dataset": name,
        "shape": list(df.shape),
        "missing_per_col": {k: int(v) for k, v in df.isnull().sum()[lambda s: s > 0].items()},
        "duplicate_rows": int(
            df.drop(columns=["__source_file"], errors="ignore").duplicated().sum()
        ),
        "inf_per_col": {k: int(v) for k, v in np.isinf(num).sum()[lambda s: s > 0].items()},
        "nan_per_col": {k: int(v) for k, v in num.isna().sum()[lambda s: s > 0].items()},
        "label_values": {
            str(k): int(v)
            for k, v in df[label_col].value_counts(dropna=False).items()
        },
        "feature_ranges": feature_ranges,
        "negative_in_nonneg_candidates": neg_nonneg,
        "leakage_suspects": suspicious,
    }

    out_path = pathlib.Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    with open(out_path / f"{name}_quality.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, default=str)
    return rep


def plot_class_distribution(
    df: pd.DataFrame,
    label_col: str,
    name: str,
    out_dir: str | pathlib.Path = "results/graphs",
) -> pathlib.Path:
    """Save log-scale bar plot of raw class distribution."""
    import os
    import tempfile

    os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = pathlib.Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    df[label_col].value_counts().plot(kind="bar", log=True, ax=ax)
    ax.set_title(f"{name} class distribution (log scale)")
    ax.set_ylabel("Count (log)")
    plt.tight_layout()
    target = out_path / f"{name}_class_dist.png"
    plt.savefig(target, dpi=200)
    plt.close(fig)
    return target

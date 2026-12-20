"""Track B validation checks (schema, labels, duplicates, finite values)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def validate_track_b_frame(
    df: pd.DataFrame,
    feature_cols: list[str],
    label_col: str = "Label",
) -> dict[str, object]:
    """Return a concise audit dictionary for a loaded Track B dataframe."""
    missing_features = [c for c in feature_cols if c not in df.columns]
    present = [c for c in feature_cols if c in df.columns]
    has_label = label_col in df.columns
    null_count = int(df[present].isna().sum().sum()) if present else 0
    num = df[present].select_dtypes(include=[np.number]) if present else pd.DataFrame()
    inf_count = int(np.isinf(num.to_numpy(dtype=np.float64)).sum()) if not num.empty else 0
    dup_count = int(df.duplicated(subset=present).sum()) if present else 0
    label_values = sorted(df[label_col].dropna().unique().tolist()) if has_label else []
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_features": missing_features,
        "has_label": has_label,
        "label_values": label_values,
        "null_cells": null_count,
        "inf_cells": inf_count,
        "duplicate_feature_rows": dup_count,
        "valid": (not missing_features) and has_label and null_count == 0 and inf_count == 0,
    }

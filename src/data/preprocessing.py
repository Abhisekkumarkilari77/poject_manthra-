"""Source-fitted frozen preprocessing & leakage-safe splitting (Phase 4 & Gap 7)."""

import pathlib
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, RobustScaler
from src.utils.leakage import DataSplit, FrozenPipeline


def make_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Create median+RobustScaler numeric & mode+OrdinalEncoder categorical transformer."""
    transformers = []
    if num_cols:
        num = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", RobustScaler()),
            ]
        )
        transformers.append(("num", num, num_cols))
    if cat_cols:
        cat = Pipeline(
            [
                ("imp", SimpleImputer(strategy="most_frequent")),
                (
                    "enc",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value", unknown_value=-1
                    ),
                ),
            ]
        )
        transformers.append(("cat", cat, cat_cols))
    return ColumnTransformer(transformers, remainder="drop")


def dedupe_with_labels(X_raw: pd.DataFrame, y: np.ndarray, meta: pd.Series | None = None):
    """Drop duplicates only when features, target label, and optional metadata all match."""
    y = np.asarray(y)
    if len(X_raw) != len(y):
        raise ValueError("Feature rows and target labels must have the same length.")
    keys = X_raw.copy()
    keys["__target_label"] = y
    if meta is not None:
        if len(meta) != len(y):
            raise ValueError("Feature rows, target labels, and metadata must have the same length.")
        keys["__metadata"] = np.asarray(meta)
    mask = ~keys.duplicated(keep="first").to_numpy()
    X_clean = X_raw.iloc[mask].reset_index(drop=True)
    y_clean = y[mask]
    if meta is not None:
        return X_clean, y_clean, meta.iloc[mask].reset_index(drop=True)
    return X_clean, y_clean


def source_splits(
    X_raw: pd.DataFrame,
    y: np.ndarray,
    seed: int = 42,
    val_size: float = 0.2,
    groups: np.ndarray | None = None,
):
    """Split source rows while keeping identical groups on the same side."""
    idx = np.arange(len(X_raw))
    if groups is None:
        tr, va = train_test_split(idx, test_size=val_size, stratify=y, random_state=seed)
    else:
        groups = np.asarray(groups)
        if len(groups) != len(y):
            raise ValueError("Source rows and split groups must have the same length.")
        if np.unique(groups).size < 2:
            raise ValueError("Grouped source splitting requires at least two groups.")

        classes = np.unique(y)
        best_split = None
        best_score = float("inf")
        for tr_candidate, va_candidate in GroupShuffleSplit(
            n_splits=64, test_size=val_size, random_state=seed
        ).split(idx, y, groups):
            if not np.array_equal(np.unique(y[tr_candidate]), classes):
                continue
            if not np.array_equal(np.unique(y[va_candidate]), classes):
                continue
            size_error = abs(len(va_candidate) / len(y) - val_size)
            prevalence_error = abs(float(y[va_candidate].mean() - y.mean()))
            score = size_error + prevalence_error
            if score < best_score:
                best_split = (tr_candidate, va_candidate)
                best_score = score
        if best_split is None:
            raise ValueError(
                "Could not make a grouped source split containing every class "
                "in both partitions; provide more groups or adjust the split."
            )
        tr, va = best_split
    return tr, va


def cross_split_duplicates(A: pd.DataFrame, B: pd.DataFrame) -> int:
    """Memory-efficient exact-row overlap count via 64-bit row hashing."""
    ha = set(pd.util.hash_pandas_object(A.drop_duplicates(), index=False).to_numpy())
    hb = set(pd.util.hash_pandas_object(B.drop_duplicates(), index=False).to_numpy())
    return len(ha & hb)


def build_source(
    X_raw: pd.DataFrame,
    y: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    seed: int = 42,
    val_size: float = 0.2,
    groups: np.ndarray | None = None,
    save_dir: str | pathlib.Path | None = "results/processed",
    tag: str = "cic",
    attack_cats: pd.Series | None = None,
    shift_validation: bool = False,
):
    """Split all source observations, fit preprocessing on train ONLY, freeze, and save."""
    y = np.asarray(y)
    if len(X_raw) != len(y):
        raise ValueError("Source feature rows and target labels must have the same length.")
    X_raw = X_raw.reset_index(drop=True)
    if attack_cats is not None:
        if len(attack_cats) != len(y):
            raise ValueError("Source features, labels, and attack categories must have the same length.")
        attack_cats = attack_cats.reset_index(drop=True)

    tr, va = source_splits(X_raw, y, seed=seed, val_size=val_size, groups=groups)

    # Optional source-internal shift validation: move one minority attack category
    # exclusively into source_val so D(x) calibration sees unfamiliar source attacks.
    # Moving attack categories between splits would break group isolation.
    if shift_validation and attack_cats is not None and groups is None:
        atk_vals = attack_cats.iloc[tr][y[tr] == 1].value_counts()
        if len(atk_vals) >= 2:
            held_cat = atk_vals.index[-1]
            move_mask = (attack_cats.iloc[tr] == held_cat).to_numpy()
            if move_mask.sum() >= 20 and (~move_mask).sum() >= 50:
                va = np.concatenate([va, tr[move_mask]])
                tr = tr[~move_mask]

    raw_tr = X_raw.iloc[tr].reset_index(drop=True)
    raw_va = X_raw.iloc[va].reset_index(drop=True)
    s_train_raw = DataSplit(f"{tag}_train", "source_train", None, y[tr], raw_tr)
    pipe = FrozenPipeline(make_preprocessor(num_cols, cat_cols)).fit(s_train_raw).freeze()

    Xtr = pipe.transform(raw_tr)
    Xva = pipe.transform(raw_va)
    s_train = DataSplit(f"{tag}_train", "source_train", Xtr, y[tr], raw_tr)
    s_val = DataSplit(f"{tag}_val", "source_val", Xva, y[va], raw_va)

    if save_dir is not None:
        sd = pathlib.Path(save_dir)
        sd.mkdir(parents=True, exist_ok=True)
        np.save(sd / f"{tag}_s{seed}_split_train_idx.npy", tr)
        np.save(sd / f"{tag}_s{seed}_split_val_idx.npy", va)
        joblib.dump(pipe.inner, sd / f"{tag}_s{seed}_preprocessor.joblib")

    return pipe, s_train, s_val


def apply_target(
    pipe: FrozenPipeline,
    X_raw_target: pd.DataFrame,
    y_target: np.ndarray,
    tag: str,
) -> DataSplit:
    """Apply frozen source pipeline to target dataset without touching labels or fitting."""
    y_clean = np.asarray(y_target)
    if len(X_raw_target) != len(y_clean):
        raise ValueError("Target feature rows and labels must have the same length.")
    X_clean = X_raw_target.reset_index(drop=True)
    Xt = pipe.transform(X_clean)
    return DataSplit(f"{tag}_test", "target_test", Xt, y_clean, X_clean)

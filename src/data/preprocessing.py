"""Source-fitted frozen preprocessing & leakage-safe splitting (Phase 4 & Gap 7)."""

import hashlib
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


FOUR_WAY_TAGS = {
    "E1_cic", "E2_cic", "E3_unsw", "E4_unsw", "E5_ton", "E6_ton",
}
PARTITIONS = {"train": "train", "calibration": "cal", "selection": "sel",
              "final_validation": "fval"}


def qualified_split_paths(directory, tag, seed):
    """Logical quarantine: never resolve unqualified historical four-way files."""
    if tag not in FOUR_WAY_TAGS:
        raise ValueError(f"Expected experiment-qualified four-way tag, got {tag!r}")
    prefix = f"{tag}_s{int(seed)}_4way_"
    paths = {role: pathlib.Path(directory) / f"{prefix}{code}_idx.npy"
             for role, code in PARTITIONS.items()}
    paths["preprocessor"] = pathlib.Path(directory) / f"{prefix}preprocessor.joblib"
    return paths


def inspect_split_bundle(directory, tag, seed, X, y, splits, expected=None):
    """Bind saved positions and fitted transformer bytes to this ordered cohort."""
    paths = qualified_split_paths(directory, tag, seed)
    y = np.asarray(y)
    if len(X) != len(y) or not len(y):
        raise ValueError("Source cohort row count mismatch")
    digest = hashlib.sha256(repr((tag, seed, list(X.columns), list(X.dtypes))).encode())
    digest.update(pd.util.hash_pandas_object(X, index=False).values.tobytes())
    digest.update(y.astype(np.int64).tobytes())
    identity = {"cohort_sha256": digest.hexdigest(), "source_rows": len(y),
                "tag": tag, "seed": seed}
    files = {}
    indices = {}
    for name, file in paths.items():
        with file.open("rb") as stream:
            file_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        files[name] = {**identity, "filename": file.name, "sha256": file_hash}
        if name == "preprocessor":
            files[name]["fit_rows"] = len(splits["train"].y)
            continue
        idx = np.load(file, allow_pickle=False)
        if (idx.ndim != 1 or idx.dtype.kind not in "iu" or not len(idx)
                or idx.min() < 0 or idx.max() >= len(y)
                or not np.array_equal(y[idx], splits[name].y)
                or not X.iloc[idx].reset_index(drop=True).equals(splits[name].raw)):
            raise ValueError(f"Wrong source partition: {name}")
        files[name]["rows"] = len(idx)
        indices[name] = idx
    if not np.array_equal(np.sort(np.concatenate(list(indices.values()))), np.arange(len(y))):
        raise ValueError("Saved partitions do not cover the source exactly once")
    record = {**identity, "files": files}
    if expected is not None and expected != record:
        raise ValueError("Split bundle digest or cohort mismatch")
    return indices, record


def build_source_four_way(
    X_raw: pd.DataFrame,
    y: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    seed: int = 42,
    train_size: float = 0.6,
    cal_size: float = 0.1,
    sel_size: float = 0.1,
    groups: np.ndarray | None = None,
    save_dir: str | pathlib.Path | None = None,
    tag: str = "cic",
) -> tuple:
    """Four-way source split: training / calibration / parameter-selection / final-validation.

    Partition roles (Gap 7):
      source_train      — fit preprocessing and model
      source_calibration — fit probability calibration only
      source_selection  — select threshold, risk weights, tau_e (treated as source_val)
      source_final_validation — final source check; never used for selection

    Returns (pipe, s_train, s_cal, s_sel, s_fval).
    """
    if save_dir is not None:
        qualified_split_paths(save_dir, tag, seed)
    y = np.asarray(y)
    X_raw = X_raw.reset_index(drop=True)
    n = len(X_raw)
    if len(y) != n:
        raise ValueError("Source features and labels must have the same length.")
    if not 0 < train_size < 1 or not 0 < cal_size < 1 or not 0 < sel_size < 1:
        raise ValueError("All four-way split fractions must be between zero and one.")
    if train_size + cal_size + sel_size >= 1:
        raise ValueError("Four-way split fractions must leave rows for final validation.")
    if groups is not None:
        groups = np.asarray(groups)
        if len(groups) != n:
            raise ValueError("Source rows and split groups must have the same length.")
    else:
        groups = pd.util.hash_pandas_object(X_raw, index=False).to_numpy()

    # Split 1: training vs rest
    rest_size = 1.0 - train_size
    tr, rest = source_splits(X_raw, y, seed=seed, val_size=rest_size, groups=groups)

    # Split 2: calibration vs (selection + final-val) from rest
    rest_X = X_raw.iloc[rest].reset_index(drop=True)
    rest_y = y[rest]
    rest_groups = groups[rest] if groups is not None else None
    sel_fval_size = (sel_size + (1.0 - train_size - cal_size - sel_size)) / rest_size
    sel_fval_size = float(np.clip(sel_fval_size, 0.05, 0.95))
    cal_local, sel_fval_local = source_splits(
        rest_X, rest_y, seed=seed + 1, val_size=sel_fval_size, groups=rest_groups
    )
    cal = rest[cal_local]
    sel_fval = rest[sel_fval_local]

    # Split 3: selection vs final-val from sel_fval
    sf_X = X_raw.iloc[sel_fval].reset_index(drop=True)
    sf_y = y[sel_fval]
    sf_groups = groups[sel_fval] if groups is not None else None
    fval_fraction = (1.0 - train_size - cal_size - sel_size) / (sel_size + (1.0 - train_size - cal_size - sel_size))
    fval_fraction = float(np.clip(fval_fraction, 0.05, 0.95))
    sel_local, fval_local = source_splits(
        sf_X, sf_y, seed=seed + 2, val_size=fval_fraction, groups=sf_groups
    )
    sel = sel_fval[sel_local]
    fval = sel_fval[fval_local]
    split_indices = {
        "train": np.asarray(tr, dtype=np.int64),
        "calibration": np.asarray(cal, dtype=np.int64),
        "selection": np.asarray(sel, dtype=np.int64),
        "final_validation": np.asarray(fval, dtype=np.int64),
    }
    all_indices = np.concatenate(list(split_indices.values()))
    if len(all_indices) != n or len(np.unique(all_indices)) != n:
        raise RuntimeError("Four-way source split is not a full disjoint partition.")
    if groups is not None:
        group_sets = {
            name: set(groups[indices].tolist())
            for name, indices in split_indices.items()
        }
        names = list(group_sets)
        for i, name in enumerate(names):
            for other in names[i + 1 :]:
                if group_sets[name] & group_sets[other]:
                    raise RuntimeError(
                        f"Duplicate-feature groups crossed {name} and {other} splits."
                    )
    for name, indices in split_indices.items():
        if set(np.unique(y[indices])) != set(np.unique(y)):
            raise RuntimeError(f"Four-way {name} split does not contain every class.")

    raw_tr = X_raw.iloc[tr].reset_index(drop=True)
    raw_cal = X_raw.iloc[cal].reset_index(drop=True)
    raw_sel = X_raw.iloc[sel].reset_index(drop=True)
    raw_fval = X_raw.iloc[fval].reset_index(drop=True)

    s_train_raw = DataSplit(f"{tag}_train", "source_train", None, y[tr], raw_tr)
    pipe = FrozenPipeline(make_preprocessor(num_cols, cat_cols)).fit(s_train_raw).freeze()

    s_train = DataSplit(f"{tag}_train", "source_train", pipe.transform(raw_tr), y[tr], raw_tr)
    s_cal = DataSplit(f"{tag}_cal", "source_calibration", pipe.transform(raw_cal), y[cal], raw_cal)
    s_sel = DataSplit(f"{tag}_sel", "source_val", pipe.transform(raw_sel), y[sel], raw_sel)
    s_fval = DataSplit(
        f"{tag}_fval",
        "source_final_validation",
        pipe.transform(raw_fval),
        y[fval],
        raw_fval,
    )

    if save_dir is not None:
        sd = pathlib.Path(save_dir)
        sd.mkdir(parents=True, exist_ok=True)
        paths = qualified_split_paths(sd, tag, seed)
        for name, idx in split_indices.items():
            with paths[name].open("xb") as stream:
                np.save(stream, idx, allow_pickle=False)
        with paths["preprocessor"].open("xb") as stream:
            joblib.dump(pipe.inner, stream)

    return pipe, s_train, s_cal, s_sel, s_fval


def split_manifest(
    tag: str,
    seed: int,
    partitions: dict,  # name -> DataSplit
    groups: dict[str, np.ndarray] | None = None,
) -> dict:
    """Record partition sizes and class counts for leakage audit evidence."""
    manifest = {"tag": tag, "seed": seed, "partitions": {}}
    for name, split in partitions.items():
        y = np.asarray(split.y)
        part = {
            "role": split.role,
            "rows": int(len(y)),
            "attack": int((y == 1).sum()),
            "normal": int((y == 0).sum()),
            "attack_prevalence": float((y == 1).mean()),
        }
        if groups is not None:
            if name not in groups:
                raise ValueError(f"No duplicate-group values supplied for partition {name}.")
            group_values = np.asarray(groups[name])
            if len(group_values) != len(y):
                raise ValueError(f"Duplicate-group values do not align with partition {name}.")
            part["unique_duplicate_groups"] = int(np.unique(group_values).size)
            unique_groups = np.sort(
                pd.util.hash_pandas_object(
                    pd.Series(pd.unique(group_values)), index=False
                ).to_numpy(dtype=np.uint64)
            )
            part["duplicate_group_hash_sha256"] = hashlib.sha256(
                unique_groups.tobytes()
            ).hexdigest()
        manifest["partitions"][name] = part
    return manifest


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
    required_columns = getattr(pipe.inner, "feature_names_in_", None)
    if required_columns is not None:
        required_columns = list(required_columns)
        missing = [column for column in required_columns if column not in X_clean.columns]
        if missing:
            X_clean = X_clean.copy()
            for column in missing:
                X_clean[column] = np.nan
        X_clean = X_clean.reindex(columns=required_columns)
    Xt = pipe.transform(X_clean)
    return DataSplit(f"{tag}_test", "target_test", Xt, y_clean, X_clean)

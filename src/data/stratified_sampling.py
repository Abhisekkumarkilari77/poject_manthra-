"""Attack-category stratified sampling for CIC-IDS2017 and other datasets.

Improvement rationale (evidence-based):
- CIC seed 11 sampling report shows Heartbleed=2, Bot=135, Web Attacks=155
  vs BENIGN=160k+ in a 200k-row sample.
- Random reservoir sampling under-represents rare attack categories.
- Stratified sampling by attack category ensures every attack type has a
  minimum floor representation, improving minority-class recall.
- This operates on the raw DataFrame BEFORE preprocessing — no leakage.
"""

import numpy as np
import pandas as pd


def stratified_attack_sample(
    df: pd.DataFrame,
    label_col: str,
    attack_cat_col: str | None,
    max_rows: int,
    benign_label: str | int | list = "BENIGN",
    min_attack_per_cat: int = 200,
    seed: int = 42,
) -> pd.DataFrame:
    """Sample `max_rows` rows with guaranteed minimum per attack category.

    Strategy:
    1. Separate benign and attack rows.
    2. For each attack category, ensure at least `min_attack_per_cat` rows
       (or all rows if fewer exist).
    3. Fill remaining budget proportionally from benign and attack pools.
    4. Shuffle and return.

    Args:
        df: Raw DataFrame with label and optional attack category columns.
        label_col: Column name for binary/multi-class label.
        attack_cat_col: Column name for attack category (None = use label_col).
        max_rows: Total row budget.
        benign_label: Value(s) indicating benign traffic.
        min_attack_per_cat: Minimum rows guaranteed per attack category.
        seed: Random seed for reproducibility.

    Returns:
        Stratified sample DataFrame with reset index.
    """
    rng = np.random.default_rng(seed)

    if isinstance(benign_label, (str, int)):
        benign_set = {str(benign_label).strip().lower()}
    else:
        benign_set = {str(v).strip().lower() for v in benign_label}

    label_str = df[label_col].astype(str).str.strip().str.lower()
    is_benign = label_str.isin(benign_set)
    benign_df = df[is_benign].copy()
    attack_df = df[~is_benign].copy()

    if len(attack_df) == 0:
        # No attacks — just sample benign
        n = min(max_rows, len(benign_df))
        return benign_df.sample(n=n, random_state=int(rng.integers(0, 2**31))).reset_index(drop=True)

    # Determine attack categories
    cat_col = attack_cat_col if (attack_cat_col and attack_cat_col in df.columns) else label_col
    attack_df["__cat__"] = attack_df[cat_col].astype(str).str.strip()
    categories = attack_df["__cat__"].unique()

    # Phase 1: guarantee minimum per category
    guaranteed_parts = []
    remaining_attack = attack_df.copy()
    for cat in categories:
        cat_rows = attack_df[attack_df["__cat__"] == cat]
        n_take = min(min_attack_per_cat, len(cat_rows))
        if n_take > 0:
            taken = cat_rows.sample(n=n_take, random_state=int(rng.integers(0, 2**31)))
            guaranteed_parts.append(taken)
            remaining_attack = remaining_attack.drop(taken.index)

    guaranteed = pd.concat(guaranteed_parts, ignore_index=True) if guaranteed_parts else pd.DataFrame()
    n_guaranteed = len(guaranteed)

    if n_guaranteed >= max_rows:
        # Budget exhausted by guarantees — truncate proportionally
        result = guaranteed.sample(n=max_rows, random_state=int(rng.integers(0, 2**31)))
        result = result.drop(columns=["__cat__"], errors="ignore")
        return result.reset_index(drop=True)

    remaining_budget = max_rows - n_guaranteed

    # Phase 2: fill remaining budget — 50% benign, 50% remaining attacks,
    # backfilling from the other pool if one pool is exhausted.
    n_extra_attack = min(remaining_budget // 2, len(remaining_attack))
    n_extra_benign = min(remaining_budget - n_extra_attack, len(benign_df))
    shortfall = remaining_budget - (n_extra_attack + n_extra_benign)
    if shortfall > 0 and len(remaining_attack) > n_extra_attack:
        n_extra_attack += min(shortfall, len(remaining_attack) - n_extra_attack)

    parts = [guaranteed]
    if n_extra_attack > 0:
        parts.append(
            remaining_attack.sample(n=n_extra_attack, random_state=int(rng.integers(0, 2**31)))
        )
    if n_extra_benign > 0:
        parts.append(
            benign_df.sample(n=n_extra_benign, random_state=int(rng.integers(0, 2**31)))
        )

    result = pd.concat(parts, ignore_index=True)
    result = result.drop(columns=["__cat__"], errors="ignore")
    result = result.sample(frac=1, random_state=int(rng.integers(0, 2**31))).reset_index(drop=True)
    return result


def sampling_report(df: pd.DataFrame, label_col: str, attack_cat_col: str | None) -> pd.DataFrame:
    """Return per-category row counts for a sampled DataFrame."""
    cat_col = attack_cat_col if (attack_cat_col and attack_cat_col in df.columns) else label_col
    counts = df[cat_col].astype(str).value_counts().reset_index()
    counts.columns = ["category", "count"]
    counts["fraction"] = counts["count"] / len(df)
    return counts

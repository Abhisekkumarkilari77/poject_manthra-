"""Feature constraint validator V(x) and hard-invalidity flags (Gaps 2 & 4)."""

import ast
import numpy as np
import pandas as pd
import yaml


def _expr_identifiers(expr: str) -> set[str]:
    """Extract candidate column/identifier names from a pandas eval expression."""
    tree = ast.parse(expr, mode="eval")
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
    return names - {"True", "False", "abs"}


class ConstraintValidator:
    """Evaluate semantic/physical flow constraints defined in YAML."""

    def __init__(self, path: str = "configs/constraints.yaml"):
        with open(path, "r", encoding="utf-8") as f:
            self.rules = yaml.safe_load(f)["rules"]

    def score(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return (V in [0, 1], hard_invalid boolean array) for raw harmonised flows."""
        n = len(df)
        viol = np.zeros(n, dtype=np.float64)
        appl = np.zeros(n, dtype=np.float64)
        hard = np.zeros(n, dtype=bool)
        cols = set(df.columns)

        active_rules = []
        needed_cols: set[str] = set()
        for r in self.rules:
            needed = _expr_identifiers(r["check"]) | (
                _expr_identifiers(r["applies"]) if r["applies"] != "True" else set()
            )
            if needed <= cols:
                active_rules.append(r)
                needed_cols |= needed

        if not active_rules:
            return np.zeros(n, dtype=np.float32), hard

        # Copy and cast only referenced numeric columns to float64 for pandas.eval
        df_eval = df[sorted(needed_cols)].copy()
        num_cols_in_df = df_eval.select_dtypes(include=[np.number]).columns.tolist()
        if num_cols_in_df:
            df_eval[num_cols_in_df] = df_eval[num_cols_in_df].astype(np.float64)

        for r in active_rules:
            try:
                a = (
                    df_eval.eval(r["applies"]).fillna(False)
                    if r["applies"] != "True"
                    else pd.Series(True, index=df_eval.index)
                )
                ok = df_eval.eval(r["check"]).fillna(False)
            except Exception:
                # Skip rules that cannot be evaluated (e.g. unsupported pandas.eval syntax)
                continue
            bad = (~ok) & a
            a_np = a.to_numpy(dtype=bool)
            b_np = bad.to_numpy(dtype=bool)
            appl += a_np
            viol += b_np
            if r.get("critical", False):
                hard |= b_np

        V = np.divide(viol, np.maximum(appl, 1.0)).astype(np.float32)
        return V, hard

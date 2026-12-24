"""Feature constraint validator V(x) and hard-invalidity flags (Gaps 2 & 4)."""

import ast
import operator
import numpy as np
import pandas as pd
import yaml


_CMP_OPS = {
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}


def _expr_identifiers(expr: str) -> set[str]:
    """Extract candidate column/identifier names from a pandas eval expression."""
    tree = ast.parse(expr, mode="eval")
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
    return names - {"True", "False", "abs"}


def _eval_numpy_ast(node: ast.AST, cols: dict[str, np.ndarray], n: int):
    """Fast vectorized evaluator for constraint ASTs on NumPy column arrays."""
    if isinstance(node, ast.Expression):
        return _eval_numpy_ast(node.body, cols, n)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id == "True":
            return np.ones(n, dtype=bool)
        if node.id == "False":
            return np.zeros(n, dtype=bool)
        return cols[node.id]
    if isinstance(node, ast.UnaryOp):
        val = _eval_numpy_ast(node.operand, cols, n)
        if isinstance(node.op, (ast.Invert, ast.Not)):
            return ~np.asarray(val, dtype=bool)
        if isinstance(node.op, ast.USub):
            return -val
        raise ValueError(f"Unsupported unary op: {node.op}")
    if isinstance(node, ast.BinOp):
        left = _eval_numpy_ast(node.left, cols, n)
        right = _eval_numpy_ast(node.right, cols, n)
        if isinstance(node.op, ast.BitAnd):
            return np.asarray(left, dtype=bool) & np.asarray(right, dtype=bool)
        if isinstance(node.op, ast.BitOr):
            return np.asarray(left, dtype=bool) | np.asarray(right, dtype=bool)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        raise ValueError(f"Unsupported binary op: {node.op}")
    if isinstance(node, ast.BoolOp):
        vals = [np.asarray(_eval_numpy_ast(v, cols, n), dtype=bool) for v in node.values]
        out = vals[0].copy()
        for v in vals[1:]:
            out = (out & v) if isinstance(node.op, ast.And) else (out | v)
        return out
    if isinstance(node, ast.Compare):
        left = _eval_numpy_ast(node.left, cols, n)
        out = np.ones(n, dtype=bool)
        cur = left
        for op, comp in zip(node.ops, node.comparators):
            fn = _CMP_OPS.get(type(op))
            if fn is None:
                raise ValueError(f"Unsupported compare op: {op}")
            right = _eval_numpy_ast(comp, cols, n)
            with np.errstate(invalid="ignore"):
                res = np.asarray(fn(cur, right), dtype=bool)
            out &= res
            cur = right
        return out
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id == "abs" and len(node.args) == 1:
            return np.abs(_eval_numpy_ast(node.args[0], cols, n))
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "isin"
            and len(node.args) == 1
        ):
            arr = _eval_numpy_ast(node.func.value, cols, n)
            allowed = _eval_numpy_ast(node.args[0], cols, n)
            return np.isin(arr, list(allowed))
        raise ValueError(f"Unsupported call: {ast.dump(node.func)}")
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval_numpy_ast(elt, cols, n) for elt in node.elts]
    raise ValueError(f"Unsupported AST node: {type(node).__name__}")


class ConstraintValidator:
    """Evaluate semantic/physical flow constraints defined in YAML."""

    def __init__(self, path: str = "configs/constraints.yaml"):
        with open(path, "r", encoding="utf-8") as f:
            self.rules = yaml.safe_load(f)["rules"]
        self._compiled = []
        for r in self.rules:
            applies_str = r["applies"]
            check_str = r["check"]
            applies_ast = None if applies_str == "True" else ast.parse(applies_str, mode="eval")
            check_ast = ast.parse(check_str, mode="eval")
            needed = _expr_identifiers(check_str) | (
                _expr_identifiers(applies_str) if applies_str != "True" else set()
            )
            self._compiled.append({
                "rule": r,
                "needed": needed,
                "applies_ast": applies_ast,
                "check_ast": check_ast,
            })

    def skipped_rules(self, columns) -> list[str]:
        """Names of rules that score() ignores because their input columns are absent."""
        present = set(columns)
        return [c["rule"]["name"] for c in self._compiled if not c["needed"] <= present]

    def score(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return (V in [0, 1], hard_invalid boolean array) for raw harmonised flows."""
        n = len(df)
        viol = np.zeros(n, dtype=np.float64)
        appl = np.zeros(n, dtype=np.float64)
        hard = np.zeros(n, dtype=bool)
        cols = set(df.columns)

        active = [c for c in self._compiled if c["needed"] <= cols]
        if not active:
            return np.zeros(n, dtype=np.float32), hard

        needed_cols = set().union(*(c["needed"] for c in active))
        col_arrays: dict[str, np.ndarray] = {}
        for col in needed_cols:
            arr = df[col].to_numpy()
            if np.issubdtype(arr.dtype, np.number):
                col_arrays[col] = arr.astype(np.float64, copy=False)
            else:
                col_arrays[col] = arr

        fallback_rules = []
        for c in active:
            r = c["rule"]
            try:
                a_np = (
                    np.ones(n, dtype=bool)
                    if c["applies_ast"] is None
                    else np.asarray(_eval_numpy_ast(c["applies_ast"], col_arrays, n), dtype=bool)
                )
                ok_np = np.asarray(_eval_numpy_ast(c["check_ast"], col_arrays, n), dtype=bool)
            except Exception:
                fallback_rules.append(r)
                continue
            b_np = (~ok_np) & a_np
            appl += a_np
            viol += b_np
            if r.get("critical", False):
                hard |= b_np

        if fallback_rules:
            df_eval = df[sorted(needed_cols)].copy()
            num_cols_in_df = df_eval.select_dtypes(include=[np.number]).columns.tolist()
            if num_cols_in_df:
                df_eval[num_cols_in_df] = df_eval[num_cols_in_df].astype(np.float64)
            for r in fallback_rules:
                try:
                    a = (
                        df_eval.eval(r["applies"]).fillna(False)
                        if r["applies"] != "True"
                        else pd.Series(True, index=df_eval.index)
                    )
                    ok = df_eval.eval(r["check"]).fillna(False)
                except Exception:
                    continue
                a_np = a.to_numpy(dtype=bool)
                b_np = ((~ok) & a).to_numpy(dtype=bool)
                appl += a_np
                viol += b_np
                if r.get("critical", False):
                    hard |= b_np

        V = np.divide(viol, np.maximum(appl, 1.0)).astype(np.float32)
        return V, hard

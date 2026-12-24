"""Classification and compute-cost metrics (Phase 6)."""

import os
import tempfile
import time
import tracemalloc
import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(y, p, thr: float = 0.5) -> dict:
    """Compute balanced IDS metrics: Macro-F1, attack recall, FPR, FNR, AUROC, PR-AUC."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    has_both = len(np.unique(y)) > 1
    return {
        "accuracy": float(accuracy_score(y, yhat)),
        "precision": float(precision_score(y, yhat, zero_division=0)),
        "recall": float(recall_score(y, yhat, zero_division=0)),
        "f1": float(f1_score(y, yhat, zero_division=0)),
        "macro_f1": float(f1_score(y, yhat, average="macro", zero_division=0)),
        "attack_recall": float(tp / max(tp + fn, 1)),
        "fpr": float(fp / max(fp + tn, 1)),
        "fnr": float(fn / max(fn + tp, 1)),
        "roc_auc": float(roc_auc_score(y, p)) if has_both else float("nan"),
        "pr_auc": float(average_precision_score(y, p)) if has_both else float("nan"),
    }


def cost_metrics(model_or_fn, X, path: str | None = None, predict_fn=None) -> dict:
    """Measure per-flow inference latency (ms), serialized model size (MB), and peak memory (MB)."""
    tmp_path = None
    if path is None:
        fd, tmp_path = tempfile.mkstemp(suffix=".joblib")
        os.close(fd)
        target_path = tmp_path
    else:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        target_path = path

    try:
        joblib.dump(model_or_fn, target_path)
        size_mb = os.path.getsize(target_path) / 1e6
    except Exception:
        size_mb = float("nan")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    fn = predict_fn if predict_fn is not None else model_or_fn
    tracemalloc.start()
    t0 = time.perf_counter()
    fn(X)
    dt = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "latency_ms_per_flow": float(1000.0 * dt / max(len(X), 1)),
        "model_size_mb": float(size_mb),
        "peak_mem_mb": float(peak / 1e6),
    }

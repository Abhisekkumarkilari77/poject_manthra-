"""Exact interventional Shapley values for the fixed six-column probability forest.

During a paired traversal a path either requires a feature from x, requires
it from the background, or imposes no restriction. At a leaf with a required
x features and b required background features, a positive marginal has
weight (a-1)! b! / (a+b)! and a negative one a! (b-1)! / (a+b)!.
Pack the background rows into 64-bit sets so a traversal handles many
references together. Grouped traversal leaves their uniform weights intact.
"""
import math
import numpy as np
from numba import njit, prange, set_num_threads, config


def coefficients():
    w = np.zeros((4096, 6))
    for a in range(64):
        for b in range(64):
            if a & b:
                continue
            na, nb = a.bit_count(), b.bit_count()
            den = math.comb(na + nb, na)
            for j in range(6):
                if a & (1 << j):
                    w[a * 64 + b, j] = 1.0 / (na * den)
                if b & (1 << j):
                    w[a * 64 + b, j] = -1.0 / (nb * den)
    return w


@njit(inline="always")
def popcount(z):
    c = 0
    while z:
        z = z & (z - np.uint64(1))
        c += 1
    return c


@njit(parallel=True, cache=True)
def traverse(x, feature, threshold, left, right, value, branch, roots, full, weights):
    out = np.zeros((len(x), 6))
    for i in prange(len(x)):
        # Only unresolved splits can create more than one successor.
        stack = np.empty((96, 3), dtype=np.int64)
        active = np.empty(96, dtype=np.uint64)
        for tree in roots:
            for block in range(len(full)):
                top = 0
                stack[0, 0] = tree
                stack[0, 1] = 0
                stack[0, 2] = 0
                active[0] = full[block]
                while top >= 0:
                    z = active[top]
                    node = stack[top, 0]
                    a = stack[top, 1]
                    b = stack[top, 2]
                    top -= 1
                    while left[node] >= 0:
                        f = feature[node]
                        bit = 1 << f
                        take_left = x[i, f] <= threshold[node]
                        hot = left[node] if take_left else right[node]
                        if a & bit:
                            node = hot
                            continue
                        cold = right[node] if take_left else left[node]
                        same = z & (
                            branch[node, block] if take_left else ~branch[node, block]
                        )
                        other = z ^ same
                        if other:
                            top += 1
                            stack[top, 0] = cold
                            stack[top, 1] = a
                            stack[top, 2] = b | bit
                            active[top] = other
                            if not b & bit:
                                top += 1
                                stack[top, 0] = hot
                                stack[top, 1] = a | bit
                                stack[top, 2] = b
                                active[top] = other
                        if not same:
                            z = np.uint64(0)
                            break
                        node = hot
                        z = same
                    if z and value[node] != 0.0:
                        contribution = popcount(z) * value[node]
                        for j in range(6):
                            out[i, j] += contribution * weights[a * 64 + b, j]
    return out


def packed_forest(rf, bg):
    trees = [m.tree_ for m in rf.estimators_]
    if (
        max(t.max_depth for t in trees) > 40
        or bg.shape[1] != 6
        or not np.isfinite(bg).all()
    ):
        raise ValueError("Unsupported tree depth or background")
    roots = np.cumsum([0] + [t.node_count for t in trees[:-1]])

    def children(key):
        parts = []
        for root, t in zip(roots, trees):
            a = getattr(t, key)
            parts.append(np.where(a < 0, -1, root + a))
        return np.concatenate(parts).astype(np.int32)

    left, right = children("children_left"), children("children_right")
    f = np.concatenate([t.feature for t in trees]).astype(np.int32)
    # SHAP 0.51 dense_independent stores Node.thres and Node.value as float.
    # Threshold rounding can change a branch on the real scaled measurements.
    cut = np.concatenate([t.threshold for t in trees]).astype(np.float32)
    v = np.concatenate([t.value[:, 0, :] for t in trees])
    value = (v[:, 1] / v.sum(axis=1) / len(trees)).astype(np.float32).astype(
        float
    ) / len(bg)
    blocks = (len(bg) + 63) // 64
    mask = np.empty((len(f), blocks), dtype=np.uint64)
    full = np.packbits(np.arange(blocks * 64) < len(bg), bitorder="little").view("<u8")
    pad = np.zeros((blocks * 64, 6), dtype=np.float64)
    pad[: len(bg)] = bg
    for start in range(0, len(f), 4096):
        k = slice(start, start + 4096)
        tests = pad.T[f[k]] <= cut[k, None]
        mask[k] = np.packbits(tests, axis=1, bitorder="little").view("<u8")
    return f, cut, left, right, value, mask, roots, full, coefficients()


@njit(cache=True)
def endpoints(x, feature, threshold, left, right, value, roots):
    y = np.zeros(len(x))
    for i in range(len(x)):
        for n in roots:
            while left[n] >= 0:
                n = left[n] if x[i, feature[n]] <= threshold[n] else right[n]
            y[i] += value[n]
    return y


def explain(explainer, x, threads=3):
    if not np.isfinite(x).all() or x.shape[1] != 6:
        raise ValueError("Scaled input")
    set_num_threads(min(threads, config.NUMBA_NUM_THREADS))
    forest = packed_forest(explainer.rf, explainer.bg)
    result = traverse(x, *forest).astype(np.float32)
    ix = np.unique(np.linspace(0, len(x) - 1, min(8, len(x)), dtype=int))
    reference = explainer.phi(x[ix])
    err = float(np.max(np.abs(result[ix] - reference)))
    scores = endpoints(np.vstack([x, explainer.bg]), *forest[:5], forest[6]) * len(
        explainer.bg
    )
    predicted = scores[: len(x)]
    base = scores[len(x) :].mean()
    gap = float(np.max(np.abs(predicted - explainer.rf.predict_proba(x)[:, 1])))
    residual = float(np.max(np.abs(result.sum(axis=1, dtype=float) + base - predicted)))
    if not np.isfinite(result).all() or err > 2e-6 or residual > 2e-6:
        raise ValueError(f"TreeSHAP mismatch reference={err} additivity={residual}")
    return result, dict(
        checked=len(ix),
        max_abs_difference=err,
        max_additivity_error=residual,
        max_rf_rounding_gap=gap,
    )

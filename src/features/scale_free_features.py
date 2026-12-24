"""F_HYBRID_SCALE_FREE_V1. Byte-derived features require separate approval."""

import numpy as np
import pandas as pd

CONTRACT = "F_HYBRID_SCALE_FREE_V1"
PROTOCOLS = ("tcp", "udp", "icmp", "other", "missing")


def protocol_codes(values):
    text = pd.Series(values, dtype="string").str.strip().str.lower()
    names = text.replace(
        {
            "6": "tcp",
            "6.0": "tcp",
            "17": "udp",
            "17.0": "udp",
            "1": "icmp",
            "1.0": "icmp",
            "58": "icmp",
            "icmpv6": "icmp",
        }
    )
    names = names.fillna("missing").replace({"": "missing", "-": "missing"})
    return pd.Categorical(
        names.where(names.isin(PROTOCOLS), "other"), categories=PROTOCOLS
    ).codes


def ratios(pair):
    pair = np.asarray(pair, dtype=float)
    if (
        pair.ndim != 2
        or pair.shape[1] != 2
        or not np.isfinite(pair).all()
        or (pair < 0).any()
    ):
        raise ValueError("Expected finite nonnegative directional counts")
    f, b = pair.T
    total = f + b

    def divide(x, y):
        return np.divide(x, y, out=np.zeros_like(x), where=y > 0)

    a, c = divide(f, total), divide(b, total)
    return np.column_stack(
        (
            a,
            c,
            a - c,
            divide(np.minimum(f, b), np.maximum(f, b)),
            abs(a - c),
            np.minimum(a, c),
            np.maximum(a, c),
        )
    )


def features(packets, protocol, byte_counts=None, *, packet_size_verified=False):
    result = {}
    for name, values in (("packet", packets), ("byte", byte_counts)):
        if values is None:
            continue
        for key, col in zip(
            (
                "forward",
                "backward",
                "asymmetry",
                "balance",
                "absolute",
                "minimum",
                "maximum",
            ),
            ratios(values).T,
        ):
            result[f"{name}_{key}"] = col
        result[f"{name}_backward_zero"] = np.asarray(values)[:, 1] == 0
        result[f"{name}_forward_zero"] = np.asarray(values)[:, 0] == 0
    if packet_size_verified:
        if byte_counts is None:
            raise ValueError("Missing verified bytes")
        result["mean_packet_bytes"] = np.sum(byte_counts, 1) / np.maximum(
            1, np.sum(packets, 1)
        )
    codes = protocol_codes(protocol)
    for i, key in enumerate(PROTOCOLS):
        result["proto_" + key] = codes == i
    return pd.DataFrame(result)


def representation(raw, mode="packet_protocol"):
    """Raw columns are seconds, forward, backward, protocol code."""
    d, f, b, p = raw.T
    if mode == "F01":
        return np.column_stack(
            (d, f, b, f + b, (f + b) / np.maximum(d, 1e-6), f / (b + 1))
        )
    r = ratios(raw[:, 1:3])
    if mode == "F02":
        return r[:, :4]
    if mode == "invariant":
        return r[:, 4:]
    if mode != "packet_protocol":
        raise ValueError(mode)
    return np.column_stack((r, f == 0, b == 0, p[:, None] == np.arange(len(PROTOCOLS))))

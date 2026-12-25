"""Shared feature contract (G8) and valid changes of a flow (G9)."""
from __future__ import annotations

import numpy as np

FEATURES = {
    "log_duration": "flow duration, seconds", "log_fwd_packets": "packets from the initiator",
    "log_bwd_packets": "packets from the responder", "log_fwd_bytes": "IP bytes from the initiator",
    "log_bwd_bytes": "IP bytes from the responder", "fwd_mean_size": "IP bytes per forward packet",
    "bwd_mean_size": "IP bytes per backward packet", "log_packet_rate": "packets per second",
    "log_byte_rate": "IP bytes per second", "fwd_packet_share": "forward packets / all packets",
    "fwd_byte_share": "forward bytes / all bytes", "no_reply": "1 if no backward packet", "is_udp": "1 for UDP, 0 for TCP",
}
NAMES = list(FEATURES)


def features(p: np.ndarray) -> np.ndarray:
    """Primitives (duration, packets, IP bytes, UDP flag) to model inputs. Derived values always stay consistent."""
    duration, fp, bp, fb, bb, udp = np.asarray(p, dtype=float).T
    packets, volume = fp + bp, fb + bb
    clock = np.maximum(duration, 1e-3)  # coarser of the two exporters' useful resolutions
    return np.column_stack([
        np.log1p(duration), np.log1p(fp), np.log1p(bp), np.log1p(fb), np.log1p(bb),
        np.divide(fb, fp, out=np.zeros_like(fb), where=fp > 0) / 1500, np.divide(bb, bp, out=np.zeros_like(bb), where=bp > 0) / 1500,
        np.log1p(packets / clock), np.log1p(volume / clock), fp / packets, fb / np.maximum(volume, 1), bp == 0, udp,
    ]).astype(np.float32)


def perturb(p: np.ndarray, strength: float, rng) -> np.ndarray:
    """Random valid change: the sender may only slow the flow, add forward packets or pad them."""
    q = np.array(p, dtype=float)
    n = len(q)
    grow = lambda: np.exp(rng.random(n) * np.log(strength) * (rng.random(n) < 0.7))
    q[:, 0] = q[:, 0] * grow() + (grow() - 1) * 0.01
    extra = np.floor(q[:, 1] * (grow() - 1) + rng.random(n))
    extra[q[:, 1] == 0] = 0
    size = np.divide(q[:, 3], q[:, 1], out=np.zeros(n), where=q[:, 1] > 0)
    q[:, 1] += extra
    new_size = np.minimum(np.maximum(size * grow(), size), np.maximum(size, 1500))
    q[:, 3] = np.where(q[:, 1] > 0, np.maximum(np.floor(new_size * q[:, 1]), p[:, 3] + 46 * extra), 0)
    return q


def valid_change(p: np.ndarray, q: np.ndarray, strength: float) -> np.ndarray:
    """True where q is allowed: nothing removed, responder untouched, limits respected."""
    untouched = (q[:, [2, 4, 5]] == p[:, [2, 4, 5]]).all(1)
    grown = (q[:, [0, 1, 3]] >= p[:, [0, 1, 3]]).all(1)
    limits = (q[:, 0] <= p[:, 0] * strength + (strength - 1) * 0.01 + 1e-9) & (q[:, 1] <= p[:, 1] * strength + 1)
    packets = q[:, 1] == np.floor(q[:, 1])
    return untouched & grown & limits & packets


def noise(p: np.ndarray, level: float, rng) -> np.ndarray:
    """Harmless measurement noise on duration only."""
    q = np.array(p, dtype=float)
    q[:, 0] *= 1 + rng.uniform(-level, level, len(q))
    return q


def sensor_error(p: np.ndarray, timing: float, loss: float, rng) -> np.ndarray:
    """What a slightly faulty sensor records: a duration error and randomly lost packets with their bytes."""
    q = np.array(p, dtype=float)
    q[:, 0] *= 1 + rng.uniform(-timing, timing, len(q))
    for packets, volume in ((1, 3), (2, 4)):
        n = q[:, packets].astype(np.int64)
        kept = n - rng.binomial(n, loss)
        q[:, volume] = np.where(n > 0, np.maximum(np.round(q[:, volume] * kept / np.maximum(n, 1)), 46 * kept), 0)
        q[:, packets] = kept
    empty = q[:, 1] + q[:, 2] == 0  # a flow with no recorded packet does not exist, so one packet is kept
    q[empty, 1:5] = p[empty, 1:5]
    return q

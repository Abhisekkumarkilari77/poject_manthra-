"""Validity signal V: is the mean IP packet size plausible for this kind of flow?

Fitted on source training traffic only, without labels. Uses bytes and protocol, which the frozen
classifier does not see. 0 means typical, 1 means never seen in the source.
"""
from __future__ import annotations

import numpy as np

UNKNOWN = 0.5  # a known protocol whose bytes cannot be converted: neither typical nor unusual


class SizeConsistency:
    def __init__(self, packet_bins, minimum_bin_rows: int, size_tolerance: float):
        self.edges = np.asarray(packet_bins, dtype=float)
        self.minimum = int(minimum_bin_rows)
        self.tolerance = float(size_tolerance)
        self.reference_: dict | None = None
        self.known_: set | None = None

    def _sides(self, packets, ip_bytes):
        for side in (0, 1):
            n = np.asarray(packets)[:, side].astype(float)
            with np.errstate(divide="ignore", invalid="ignore"):
                size = np.asarray(ip_bytes)[:, side] / n
            yield side, n > 0, size, np.digitize(n, self.edges)

    def fit(self, protocol, packets, ip_bytes) -> "SizeConsistency":
        protocol = np.asarray(protocol)
        values, counts = np.unique(protocol, return_counts=True)
        self.known_ = {int(v) for v, c in zip(values, counts) if c >= self.minimum}
        self.reference_ = {}
        for side, present, size, bins in self._sides(packets, ip_bytes):
            usable = present & np.isfinite(size)
            for p in self.known_:
                rows = usable & (protocol == p)
                for b in (None, *np.unique(bins[rows])):
                    part = size[rows if b is None else rows & (bins == b)]
                    if len(part) >= self.minimum:
                        self.reference_[p, side, None if b is None else int(b)] = np.sort(part)
        return self

    def score(self, protocol, packets, ip_bytes) -> np.ndarray:
        if self.reference_ is None:
            raise RuntimeError("Fit on source training traffic first")
        protocol = np.asarray(protocol)
        sides = np.full((len(protocol), 2), np.nan)
        for side, present, size, bins in self._sides(packets, ip_bytes):
            for p in np.unique(protocol[present]):
                rows = present & (protocol == p)
                if int(p) not in self.known_:
                    sides[rows, side] = 1.0
                    continue
                sides[rows & ~np.isfinite(size), side] = UNKNOWN
                rows &= np.isfinite(size)
                for b in np.unique(bins[rows]):
                    pick = rows & (bins == b)
                    ref = self.reference_.get((int(p), side, int(b)), self.reference_.get((int(p), side, None)))
                    if ref is None:
                        sides[pick, side] = 1.0
                        continue
                    below = np.searchsorted(ref, size[pick] + self.tolerance, side="right") / len(ref)
                    above = 1 - np.searchsorted(ref, size[pick] - self.tolerance, side="left") / len(ref)
                    sides[pick, side] = 1 - np.minimum(1, 2 * np.minimum(below, above))
        empty = np.isnan(sides).all(axis=1)
        sides[empty] = UNKNOWN
        return np.nanmax(sides, axis=1)

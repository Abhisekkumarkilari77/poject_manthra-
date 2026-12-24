"""Convert each dataset's byte columns to one unit: IP bytes (IP header and above).

Raw columns are NOT comparable: CIC-IDS2017 and ToN-IoT `src_bytes` count payload only, while
UNSW-NB15 `sbytes` and ToN-IoT `src_ip_bytes` count IP headers too. No function here reads labels.
"""
from __future__ import annotations

import numpy as np

IPV4_HEADER = 20
UDP_HEADER = 8
TCP, UDP, ICMP = 6, 17, 1


def cic_ip_bytes(payload, packets, transport_header, protocol) -> np.ndarray:
    """CICFlowMeter payload to IP bytes. TCP needs `Fwd/Bwd Header Length`; other protocols give NaN."""
    payload, packets, header = (np.asarray(v, dtype=float) for v in (payload, packets, transport_header))
    protocol = np.asarray(protocol)
    out = np.full(len(payload), np.nan)
    udp = protocol == UDP
    out[udp] = payload[udp] + (IPV4_HEADER + UDP_HEADER) * packets[udp]
    # CICFlowMeter sometimes writes overflowed (negative or too small) header totals
    tcp = (protocol == TCP) & (header >= 20 * packets) & (header <= 60 * packets)
    out[tcp] = payload[tcp] + header[tcp] + IPV4_HEADER * packets[tcp]
    out[(payload < 0) | (packets < 0)] = np.nan
    return out


def unsw_ip_bytes(total_bytes, protocol) -> np.ndarray:
    """Argus `sbytes`/`dbytes` already count IP bytes for TCP and UDP. Other protocols are unverified."""
    return np.where(np.isin(protocol, (TCP, UDP)), np.asarray(total_bytes, dtype=float), np.nan)


def ton_ip_bytes(ip_bytes, protocol) -> np.ndarray:
    """Zeek `src_ip_bytes`/`dst_ip_bytes`. The payload column `src_bytes` must not be used."""
    return np.where(np.isin(protocol, (TCP, UDP)), np.asarray(ip_bytes, dtype=float), np.nan)


def agreement(converted, capture, packets, padding: float, share: float, minimum: int) -> dict:
    """Compare converted CSV bytes with bytes measured from the capture for the same packets."""
    converted, capture, packets = (np.asarray(v, dtype=float) for v in (converted, capture, packets))
    usable = np.isfinite(converted) & (packets > 0)
    total = int((packets > 0).sum())
    if usable.sum() < minimum:
        return dict(flows=total, converted=int(usable.sum()), verdict="TOO_FEW_FLOWS")
    extra = (converted[usable] - capture[usable]) / packets[usable]
    # flows whose value cannot be converted count against the shares
    exact = float((extra == 0).sum() / total)
    bounded = float(((extra >= 0) & (extra <= padding)).sum() / total)
    verdict = "EXACT" if exact >= share else "BOUNDED" if bounded >= share else "NOT_VERIFIED"
    return dict(flows=total, converted=int(usable.sum()), exact_share=exact, bounded_share=bounded,
                median_ratio=float(np.median(converted[usable] / capture[usable])), verdict=verdict)

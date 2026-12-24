"""Synthetic multi-domain network flow generator for CI and rapid pipeline verification.

Produces dataframes matching raw CIC-IDS2017, UNSW-NB15, and ToN-IoT schemas with
realistic cross-domain distribution shift (duration scales, packet rates, protocol mixes).
Synthetic results are strictly for verification and never substitute for real benchmarks.
"""

import numpy as np
import pandas as pd


def _sample_domain(
    rng: np.random.Generator,
    n: int,
    attack_frac: float,
    dur_scale: float,
    pkt_shift: float,
    byte_per_pkt_mean: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    is_atk = (rng.random(n) < attack_frac).astype(int)
    n_atk = int(is_atk.sum())

    dur = np.empty(n, dtype=np.float64)
    fwd_p = np.empty(n, dtype=np.int64)
    bwd_p = np.empty(n, dtype=np.int64)
    fwd_b = np.empty(n, dtype=np.int64)
    bwd_b = np.empty(n, dtype=np.int64)
    proto = rng.choice(["tcp", "udp", "icmp"], size=n, p=[0.7, 0.25, 0.05])
    atk_cat = np.array(["benign"] * n, dtype=object)

    ben = is_atk == 0
    nb = int(ben.sum())
    dur[ben] = rng.lognormal(mean=-0.5 + dur_scale, sigma=1.1, size=nb).clip(1e-4, 120.0)
    fwd_p[ben] = rng.poisson(lam=8.0 * pkt_shift, size=nb).clip(1, 500)
    bwd_p[ben] = rng.poisson(lam=7.0 * pkt_shift, size=nb).clip(0, 500)
    fwd_b[ben] = (fwd_p[ben] * rng.normal(byte_per_pkt_mean, 60, size=nb).clip(40, 1460)).astype(int)
    bwd_b[ben] = (bwd_p[ben] * rng.normal(byte_per_pkt_mean * 1.4, 80, size=nb).clip(40, 1460)).astype(int)

    # Split attacks into two distinct sub-profiles (enables source-internal shift validation)
    atk_idx = np.where(is_atk == 1)[0]
    half = n_atk // 2
    flood_idx, slow_idx = atk_idx[:half], atk_idx[half:]

    # Sub-profile A: high-rate flood / scan
    nf = len(flood_idx)
    dur[flood_idx] = rng.lognormal(mean=-3.2 + dur_scale, sigma=0.7, size=nf).clip(1e-5, 2.0)
    fwd_p[flood_idx] = rng.poisson(lam=45.0 * pkt_shift, size=nf).clip(2, 2000)
    bwd_p[flood_idx] = rng.poisson(lam=2.0, size=nf).clip(0, 50)
    fwd_b[flood_idx] = (fwd_p[flood_idx] * rng.normal(byte_per_pkt_mean * 0.45, 25, size=nf).clip(40, 600)).astype(int)
    bwd_b[flood_idx] = (bwd_p[flood_idx] * rng.normal(60, 15, size=nf).clip(40, 200)).astype(int)
    atk_cat[flood_idx] = "DoS_Flood"

    # Sub-profile B: slow exfiltration / C2
    ns = len(slow_idx)
    dur[slow_idx] = rng.lognormal(mean=1.2 + dur_scale, sigma=0.8, size=ns).clip(0.2, 300.0)
    fwd_p[slow_idx] = rng.poisson(lam=22.0 * pkt_shift, size=ns).clip(3, 800)
    bwd_p[slow_idx] = rng.poisson(lam=14.0 * pkt_shift, size=ns).clip(1, 500)
    fwd_b[slow_idx] = (fwd_p[slow_idx] * rng.normal(byte_per_pkt_mean * 1.6, 120, size=ns).clip(60, 1480)).astype(int)
    bwd_b[slow_idx] = (bwd_p[slow_idx] * rng.normal(byte_per_pkt_mean * 0.8, 50, size=ns).clip(40, 1200)).astype(int)
    atk_cat[slow_idx] = "Exfil_C2"

    return dur, fwd_p, bwd_p, fwd_b, bwd_b, proto, is_atk, atk_cat


def generate_synthetic_datasets(n_per_ds: int = 3000, seed: int = 42) -> dict[str, pd.DataFrame]:
    """Return {'cic': df, 'unsw': df, 'ton': df} using raw column names and units."""
    rng = np.random.default_rng(seed)

    # CIC-IDS2017: microseconds duration, IANA integer protocol, BENIGN vs attack name
    dur, fp, bp, fb, bb, proto, y, cat = _sample_domain(rng, n_per_ds, 0.25, 0.0, 1.0, 320.0)
    proto_num = pd.Series(proto).map({"tcp": 6, "udp": 17, "icmp": 1}).to_numpy()
    cic = pd.DataFrame(
        {
            "Flow Duration": (dur * 1e6).astype(np.float32),
            "Total Fwd Packets": fp.astype(np.int32),
            "Total Backward Packets": bp.astype(np.int32),
            "Total Length of Fwd Packets": fb.astype(np.int32),
            "Total Length of Bwd Packets": bb.astype(np.int32),
            "Protocol": proto_num,
            "Label": np.where(y == 0, "BENIGN", cat),
        }
    )

    # UNSW-NB15: seconds duration, string proto, 0/1 label + attack_cat
    dur, fp, bp, fb, bb, proto, y, cat = _sample_domain(rng, n_per_ds, 0.35, 0.4, 1.35, 410.0)
    unsw = pd.DataFrame(
        {
            "dur": dur.astype(np.float32),
            "spkts": fp.astype(np.int32),
            "dpkts": bp.astype(np.int32),
            "sbytes": fb.astype(np.int32),
            "dbytes": bb.astype(np.int32),
            "proto": proto,
            "label": y.astype(np.int32),
            "attack_cat": np.where(y == 0, "Normal", cat),
        }
    )

    # ToN-IoT: seconds duration, string proto, 0/1 label + type
    dur, fp, bp, fb, bb, proto, y, cat = _sample_domain(rng, n_per_ds, 0.30, -0.35, 0.85, 220.0)
    ton = pd.DataFrame(
        {
            "duration": dur.astype(np.float32),
            "src_pkts": fp.astype(np.int32),
            "dst_pkts": bp.astype(np.int32),
            "src_bytes": fb.astype(np.int32),
            "dst_bytes": bb.astype(np.int32),
            "proto": proto,
            "label": y.astype(np.int32),
            "type": np.where(y == 0, "normal", cat),
        }
    )

    return {"cic": cic, "unsw": unsw, "ton": ton}

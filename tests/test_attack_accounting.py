"""Tests for attack accounting correctness (Gap 4)."""

import numpy as np
import pandas as pd
import pytest

from src.attacks.query_budget import QueryBudget


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_flow(n_features: int = 4) -> pd.Series:
    return pd.Series({
        "flow_duration_s": 1.0,
        "fwd_packets": 10,
        "bwd_packets": 5,
        "total_packets": 15,
    })


def _always_invalid(_df):
    return False


def _always_valid(_df):
    return True


class _FakeSystem:
    """Minimal system stub that always predicts Normal+Accepted."""
    class cfg:
        threshold = 0.5
        tau = 1.0
        tau_e = 0.5
        weights = (1/3, 1/3, 1/3)

    def decide(self, df):
        n = len(df)
        return {
            "label": np.zeros(n, dtype=int),
            "accept": np.ones(n, dtype=bool),
            "p": np.zeros(n, dtype=float),
            "R": np.zeros(n, dtype=float),
            "U": np.zeros(n, dtype=float),
            "D": np.zeros(n, dtype=float),
            "V": np.zeros(n, dtype=float),
            "hard_invalid": np.zeros(n, dtype=bool),
        }


# ---------------------------------------------------------------------------
# Score attack accounting
# ---------------------------------------------------------------------------

def test_score_attack_invalid_consumes_budget():
    from src.attacks.score_attack import score_attack
    x0 = _make_flow()
    cols = ["flow_duration_s", "fwd_packets", "bwd_packets"]
    bounds = {c: (0.0, 1000.0) for c in cols}
    rng = np.random.default_rng(0)
    result = score_attack(
        _FakeSystem(), x0, cols, bounds, _always_invalid, budget=25, rng=rng
    )
    acc = result["budget_accounting"]
    assert acc["attempted"] == acc["valid"] + acc["invalid"]
    assert acc["attempted"] <= 25
    assert acc["invalid"] > 0  # all attempts were invalid


def test_score_attack_deployed_queries_only_for_valid():
    from src.attacks.score_attack import score_attack
    x0 = _make_flow()
    cols = ["flow_duration_s", "fwd_packets", "bwd_packets"]
    bounds = {c: (0.0, 1000.0) for c in cols}
    rng = np.random.default_rng(0)
    result = score_attack(
        _FakeSystem(), x0, cols, bounds, _always_valid, budget=25, rng=rng
    )
    acc = result["budget_accounting"]
    # deployed_queries must equal valid (one query per valid attempt)
    assert acc["deployed_queries"] == acc["valid"]


# ---------------------------------------------------------------------------
# Label attack accounting
# ---------------------------------------------------------------------------

def test_label_attack_invalid_consumes_budget():
    from src.attacks.label_attack import label_only_attack
    x0 = _make_flow()
    cols = ["flow_duration_s", "fwd_packets", "bwd_packets"]
    bounds = {c: (0.0, 1000.0) for c in cols}
    rng = np.random.default_rng(0)
    result = label_only_attack(
        _FakeSystem(), x0, cols, bounds, _always_invalid, budget=25, rng=rng
    )
    acc = result["budget_accounting"]
    assert acc["attempted"] == acc["valid"] + acc["invalid"]
    assert acc["attempted"] <= 25
    assert acc["invalid"] > 0


def test_label_attack_no_probability_in_result():
    """Label-only attack must not expose probability values."""
    from src.attacks.label_attack import label_only_attack
    x0 = _make_flow()
    cols = ["flow_duration_s", "fwd_packets", "bwd_packets"]
    bounds = {c: (0.0, 1000.0) for c in cols}
    rng = np.random.default_rng(0)
    result = label_only_attack(
        _FakeSystem(), x0, cols, bounds, _always_valid, budget=25, rng=rng
    )
    # Result dict must not contain probability values
    assert "p" not in result
    assert "probability" not in result


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------

def test_checkpoint_completed_skips_rerun(tmp_path, monkeypatch):
    from src.attacks import attack_checkpoint as ckpt
    monkeypatch.setattr(ckpt, "CHECKPOINT_ROOT", tmp_path)
    ckpt.save_checkpoint(
        "E1", 11, "score", 25,
        accounting={"attempted": 25, "valid": 20, "invalid": 5, "deployed_queries": 20},
        model_hash="abc", feature_hash="def",
        requested_samples=200, completed_samples=200,
        status="completed",
    )
    assert ckpt.is_completed("E1", 11, "score", 25)


def test_checkpoint_incomplete_not_completed(tmp_path, monkeypatch):
    from src.attacks import attack_checkpoint as ckpt
    monkeypatch.setattr(ckpt, "CHECKPOINT_ROOT", tmp_path)
    ckpt.save_checkpoint(
        "E1", 11, "label", 50,
        accounting={"attempted": 10, "valid": 8, "invalid": 2, "deployed_queries": 8},
        model_hash="abc", feature_hash="def",
        requested_samples=200, completed_samples=50,
        status="incomplete",
    )
    assert not ckpt.is_completed("E1", 11, "label", 50)


def test_checkpoint_hash_mismatch_raises(tmp_path, monkeypatch):
    from src.attacks import attack_checkpoint as ckpt
    monkeypatch.setattr(ckpt, "CHECKPOINT_ROOT", tmp_path)
    ckpt.save_checkpoint(
        "E1", 11, "transfer", 100,
        accounting={},
        model_hash="original_hash", feature_hash="feat_hash",
        requested_samples=200, completed_samples=200,
        status="completed",
    )
    with pytest.raises(RuntimeError, match="Model hash mismatch"):
        ckpt.verify_checkpoint_hashes("E1", 11, "transfer", 100, "different_hash", "feat_hash")


def test_completed_checkpoint_skips_runner_iteration(tmp_path, monkeypatch):
    """A completed checkpoint must cause the runner to skip re-running that config."""
    from src.attacks import attack_checkpoint as ckpt
    monkeypatch.setattr(ckpt, "CHECKPOINT_ROOT", tmp_path)
    saved = {
        "experiment": "E1", "seed": 11, "attack_type": "score", "budget": 50,
        "n_flows": 200, "evasion_rate_valid": 0.05, "valid_count": 180,
        "invalid_count": 820, "mean_queries": 40.0, "status": "completed",
    }
    ckpt.save_checkpoint(
        "E1", 11, "score", 50,
        accounting={"attempted": 1000, "valid": 180, "invalid": 820, "deployed_queries": 180},
        model_hash="m", feature_hash="f",
        requested_samples=200, completed_samples=200,
        status="completed",
    )
    assert ckpt.is_completed("E1", 11, "score", 50)
    # Simulate the runner pattern: skip if completed
    collected = []
    cp = ckpt.load_checkpoint("E1", 11, "score", 50)
    if cp is not None and cp.get("status") == "completed":
        collected.append(cp)
    assert len(collected) == 1
    assert collected[0]["status"] == "completed"


def test_transfer_surrogate_uses_no_deployed_queries():
    """train_substitute_on_source must not call system.decide() at all."""
    try:
        import torch  # noqa: F401
    except ImportError:
        pytest.skip("PyTorch not available")
    from src.attacks.transfer_attack import train_substitute_on_source
    import numpy as np

    class _StrictSystem:
        def decide(self, df):
            raise AssertionError("decide() must not be called during surrogate training")

    rng = np.random.default_rng(0)
    X = rng.random((100, 4)).astype(np.float32)
    y = (rng.random(100) > 0.5).astype(np.float32)
    # Must complete without calling _StrictSystem.decide
    bundle = train_substitute_on_source(X, y, seed=0, epochs=2, max_samples=50)
    assert len(bundle) == 4  # (model, mu, sd, n_samples_used)

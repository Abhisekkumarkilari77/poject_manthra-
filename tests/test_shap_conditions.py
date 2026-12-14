"""Tests for SHAP condition registry and matched-pair validation (Gap 5)."""

import numpy as np
import pytest

from src.explainability.shap_conditions import (
    ConditionRegistry,
    ConditionRecord,
    MIN_PAIRS,
    CONDITION_NAMES,
)
from src.explainability.shap_pairing import (
    PairCollection,
    SHAPPair,
    make_pair_id,
)


# ---------------------------------------------------------------------------
# ConditionRegistry
# ---------------------------------------------------------------------------

def test_all_four_conditions_registered():
    reg = ConditionRegistry("E1", 11)
    assert set(reg.records.keys()) == set(CONDITION_NAMES)


def test_condition_complete_when_min_pairs_met():
    rec = ConditionRecord("clean_source", "E1", 11)
    for _ in range(MIN_PAIRS):
        rec.mark_pair()
    rec.finalize()
    assert rec.status == "complete"


def test_condition_insufficient_when_below_min_pairs():
    rec = ConditionRecord("adversarial", "E1", 11)
    for _ in range(MIN_PAIRS - 1):
        rec.mark_pair()
    rec.finalize()
    assert rec.status == "insufficient_samples"


def test_registry_not_all_complete_when_one_missing():
    reg = ConditionRegistry("E1", 11)
    for cond in CONDITION_NAMES[:-1]:  # all but last
        for _ in range(MIN_PAIRS):
            reg.get(cond).mark_pair()
    reg.finalize_all()
    assert not reg.all_complete()
    assert CONDITION_NAMES[-1] in reg.missing_conditions()


def test_registry_all_complete_when_all_met():
    reg = ConditionRegistry("E1", 11)
    for cond in CONDITION_NAMES:
        for _ in range(MIN_PAIRS):
            reg.get(cond).mark_pair()
    reg.finalize_all()
    assert reg.all_complete()


def test_unknown_condition_raises():
    reg = ConditionRegistry("E1", 11)
    with pytest.raises(KeyError):
        reg.get("nonexistent_condition")


# ---------------------------------------------------------------------------
# PairCollection
# ---------------------------------------------------------------------------

def _make_pair(orig_id: int, valid: bool = True, phi_ok: bool = True) -> SHAPPair:
    phi = np.array([[0.1, 0.2, 0.3]], dtype=np.float32) if phi_ok else None
    return SHAPPair(
        pair_id=make_pair_id("E1", 11, "clean_source", orig_id),
        experiment="E1",
        seed=11,
        condition="clean_source",
        original_sample_id=orig_id,
        modified_sample_id=orig_id + 1000,
        validity_status="valid" if valid else "invalid",
        model_hash="abc",
        feature_mapping_hash="def",
        shap_config_hash="ghi",
        phi_original=phi,
        phi_modified=phi,
    )


def test_invalid_pairs_excluded_from_usable():
    col = PairCollection("clean_source", "E1", 11)
    col.add(_make_pair(0, valid=True))
    col.add(_make_pair(1, valid=False))
    col.add(_make_pair(2, valid=True))
    assert col.n_usable() == 2


def test_shap_failure_excluded_from_usable():
    col = PairCollection("adversarial", "E1", 11)
    col.add(_make_pair(0, valid=True, phi_ok=True))
    col.add(_make_pair(1, valid=True, phi_ok=False))  # SHAP failed
    assert col.n_usable() == 1


def test_phi_arrays_shape_matches_usable_pairs():
    col = PairCollection("cross_benchmark", "E1", 11)
    for i in range(5):
        col.add(_make_pair(i, valid=True))
    orig, mod = col.phi_arrays()
    assert orig.shape == (5, 3)
    assert mod.shape == (5, 3)


def test_nan_phi_excluded_from_usable():
    phi_nan = np.array([[float("nan"), 0.2, 0.3]], dtype=np.float32)
    pair = SHAPPair(
        pair_id="test",
        experiment="E1", seed=11, condition="clean_source",
        original_sample_id=0, modified_sample_id=1,
        validity_status="valid",
        model_hash="a", feature_mapping_hash="b", shap_config_hash="c",
        phi_original=phi_nan,
        phi_modified=np.array([[0.1, 0.2, 0.3]], dtype=np.float32),
    )
    assert not pair.is_usable()


# ---------------------------------------------------------------------------
# RFShap feature mismatch guard
# ---------------------------------------------------------------------------

def test_shap_explainer_rejects_wrong_feature_count():
    """RFShap.phi() must raise if input feature count differs from background."""
    from unittest.mock import MagicMock, patch
    import numpy as np

    mock_rf = MagicMock()
    mock_rf.predict_proba = MagicMock(return_value=np.array([[0.3, 0.7]]))

    bg = np.random.default_rng(0).random((50, 6)).astype(np.float32)

    with patch("src.explainability.shap_explainer._SHAP", True), \
         patch("src.explainability.shap_explainer.shap") as mock_shap:
        mock_explainer = MagicMock()
        mock_explainer.data = bg[np.random.default_rng(0).choice(len(bg), len(bg), replace=False)]
        mock_shap.TreeExplainer.return_value = mock_explainer
        mock_explainer.shap_values.return_value = np.zeros((1, 6), dtype=np.float32)

        from src.explainability.shap_explainer import RFShap
        exp = RFShap(mock_rf, bg, max_bg=50, seed=0)

        wrong_input = np.random.default_rng(1).random((1, 4)).astype(np.float32)
        with pytest.raises(ValueError, match="Feature count mismatch"):
            exp.phi(wrong_input)


def test_condition_names_match_runner_and_checker():
    """CONDITION_NAMES must exactly match the names used in run_pair.py and check_outputs.py."""
    from src.explainability.shap_conditions import CONDITION_NAMES
    expected = {"clean_source", "small_noise", "cross_benchmark", "valid_adversarial"}
    assert set(CONDITION_NAMES) == expected, (
        f"CONDITION_NAMES mismatch: {set(CONDITION_NAMES)} != {expected}"
    )


def test_insufficient_condition_blocks_gap5_completion():
    """Gap 5 must not be marked complete when any condition has fewer than MIN_PAIRS matched pairs."""
    reg = ConditionRegistry("E1", 11)
    # Fill all conditions to MIN_PAIRS except valid_adversarial
    for cond in ["clean_source", "small_noise", "cross_benchmark"]:
        for _ in range(MIN_PAIRS):
            reg.get(cond).mark_pair()
    # valid_adversarial gets only MIN_PAIRS - 1
    for _ in range(MIN_PAIRS - 1):
        reg.get("valid_adversarial").mark_pair()
    reg.finalize_all()
    assert not reg.all_complete()
    assert "valid_adversarial" in reg.missing_conditions()
    assert reg.get("valid_adversarial").status == "insufficient_samples"

import struct
import numpy as np
import pandas as pd
import pytest

from src.proposed.flows import UNIFORM, SETTINGS, check_flows, join_labels, extract
from src.proposed.risk import attack_cutoff, accept, freeze, predict, evaluate, ranks
from scripts.run_proposed_gap1 import operating, metrics
from scripts.evaluate_proposed_gaps import verify_gaps
from src.evaluation.remaining_gap_gate import load_remaining_gap_config


def test_uniform_schema_and_labels():
    assert len(UNIFORM) == len(set(UNIFORM)) == 35
    assert (
        SETTINGS["idle_timeout"],
        SETTINGS["active_timeout"],
        SETTINGS["accounting_mode"],
    ) == (30, 120, 1)
    frame = pd.DataFrame(np.zeros((2, 35)), columns=UNIFORM)
    frame["flow_id"] = [1, 2]
    frame["first_seen_ms"] = [33, 40]
    check_flows(frame)
    labels = frame[["flow_id", "first_seen_ms"]].assign(pcap_sha256="abc", label=[0, 1])
    assert join_labels(frame, labels.iloc[::-1], "abc").tolist() == [0, 1]
    with pytest.raises(ValueError):
        join_labels(frame, labels, "other")
    with pytest.raises(ValueError):
        join_labels(frame, labels.assign(first_seen_ms=40), "abc")
    with pytest.raises(ValueError):
        check_flows(frame.assign(src2dst_packets=1))


def test_offline_extractor(tmp_path):
    pytest.importorskip("nfstream")
    # A single offline Ethernet/IPv4 datagram, never transmitted.
    packet = bytes.fromhex(
        "0000000000010000000000020800"
        "4500001c0001000040110000c0000201c0000202"
        "3039303a00080000"
    )
    capture = tmp_path / "sample.pcap"
    capture.write_bytes(
        struct.pack("<IHHIIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1)
        + struct.pack("<IIII", 1600000000, 0, len(packet), len(packet))
        + packet
    )
    first = extract(capture, tmp_path)
    assert first.protocol.tolist() == [17]
    assert first.bidirectional_packets.tolist() == [1]
    assert first.bidirectional_bytes.tolist() == [28]
    pd.testing.assert_frame_equal(first, extract(capture, tmp_path))


def test_four_capture_source_selection():
    from threadpoolctl import threadpool_limits
    from scripts.run_proposed_gap1 import train
    from src.proposed.flows import capture_split

    rng = np.random.default_rng(32)
    group = np.repeat(np.arange(4), 140)
    label = np.tile([0, 1], len(group) // 2)
    x = rng.integers(0, 50, (len(group), 35)).astype(float)
    x[:, 0] = 6
    x[:, 1] = label
    with threadpool_limits(limits=1):
        winners, rows, parts = train(
            (x, group * 0, label, group, x[:, 2]), 11, by_capture=True
        )
    assert len(rows) == 8 and set(winners) == {0.05, 0.10}
    assert sorted(np.unique(group[i]).item() for i in parts) == list(range(4))
    assert all(r["source_fpr"] <= r["source_fpr_cap"] for r in rows)
    with pytest.raises(ValueError):
        capture_split(group, group * 0, 11)


def test_oracle_cannot_spend_more_than_review_budget():
    pred = np.array([1] * 5 + [0] * 15)
    label = np.array([1] + [0] * 19)
    policy = dict(method="qacs_three_signal", target_coverage=0.95, cap=0.15)
    _, _, bounds = evaluate(
        {}, [(policy, np.ones(len(pred), bool))], pred, label, dict(experiment="E1", seed=11)
    )
    assert bounds[0]["max_inspections"] == 1
    assert bounds[0]["best_possible_fpr"] == 3 / 18
    assert not bounds[0]["feasible"]


def test_frozen_caps_and_collapse():
    y = np.repeat([0, 1], 20)
    p = np.r_[np.zeros(18), 0.7, 0.8, np.repeat(0.8, 13), np.repeat(0.7, 7)]
    for row in operating(y, p):
        result = metrics(y, p, row["threshold"])
        assert result["attack_recall"] == row["source_recall"]
        assert result["fpr"] <= row["source_fpr_cap"]
    assert not metrics(y, p, 0)["gate_pass"]


def test_attack_prefix_matches_discrete_search():
    rng = np.random.default_rng(6)
    for _ in range(100):
        p = rng.integers(0, 2, 50)
        y = rng.integers(0, 2, 50)
        score = rng.integers(0, 8, 50) / 8
        for c in (0.8, 0.95):
            t = attack_cutoff(score, p, y, c)
            valid = []
            for cut in np.r_[-1, score]:
                mask = accept(score, p, cut)
                if mask.mean() >= c and np.all(mask[(p == 1) & (y == 1)]):
                    valid.append(mask.sum())
            assert accept(score, p, t).sum() == min(valid)


def test_three_signal_freeze_and_true_uncertainty():
    rng = np.random.default_rng(30)
    x = rng.random((160, 3))
    p = rng.integers(2, size=len(x))
    y = rng.integers(2, size=len(x))
    model, rules = freeze(
        x, p, y, np.arange(len(p)) // 4, load_remaining_gap_config()["gap3"]
    )
    assert np.isclose(model.weights.sum(), 1) and min(model.weights) > 0
    scores, choices = predict(model, rules, x, p)
    assert np.array_equal(scores["A1_U_only"], x[:, 0])
    for rule, mask in choices:
        if rule["method"] == "uncertainty_only":
            assert np.array_equal(mask, accept(x[:, 0], p, rule["source_threshold"]))
    assert np.allclose(ranks(x, x[:10]), ranks(x, x)[:10])
    _, rows, _ = evaluate(scores, choices, p, y, dict(experiment="E1", seed=11))
    assert all(r["auto_recall_loss"] == 0 for r in rows)


def test_guard_does_not_extrapolate_without_source_rejections():
    config = load_remaining_gap_config()["gap3"]
    x = np.full((100, 3), 0.3)
    pred = np.arange(100) % 2
    model, rules = freeze(x, pred, pred, np.arange(100), config, agreement=True)
    assert all(r["accept_all_fallback"] and r["source_threshold"] == 1 for r in rules)
    scores, choices = predict(model, rules, np.ones_like(x), pred)
    assert all(mask.all() for _, mask in choices)
    assert np.all(scores["A7_U_D_V"] == 1.0)
    x[-1] = 1
    y = pred.copy()
    y[-1] = 0
    _, policies = freeze(x, pred, y, np.arange(100), config, agreement=True)
    assert all(not p["accept_all_fallback"] and p["source_fpr"] == 0 for p in policies)


def test_local_donors_are_matched_on_retained_features():
    from scripts.evaluate_proposed_local_shap import local_masks

    train = np.array([[0., 1., 2.], [1., 4., 5.], [5., 2., 9.]])
    x = np.array([[0., 1., 9.], [1., 9., 5.]])
    columns = np.array([[0, 1], [1, 2]])
    result = local_masks(x, columns, train, k=1)
    np.testing.assert_equal(result[:, 0], train[[2, 1]])


def test_coverage_is_required_even_when_other_metrics_pass():
    from src.evaluation.remaining_gap_gate import SUPPORTED_RUNS

    base = dict(
        mode="source_calibrated",
        source_threshold=1.0,
        accepted_tp=5,
        total_attacks=10,
        auto_recall=0.5,
        attack_recall_accepted=0.5,
        fpr_accepted=0.03,
    )
    rows = []
    for exp, seed in SUPPORTED_RUNS:
        for name in ("rf_no_abstention", "uncertainty_only", "qacs_three_signal"):
            for c in [1.0] if name == "rf_no_abstention" else [0.8, 0.95]:
                rows.append(
                    dict(
                        base,
                        experiment=exp,
                        seed=seed,
                        method=name,
                        coverage=0.79,
                        target_coverage=c,
                        data_mode="real",
                        model_hash="m",
                        feature_mapping_hash="f",
                        run_id=f"{exp}-{seed}",
                        leakage_audit_sha256="a" * 64,
                        leakage_passed=True,
                    )
                )
    _, gate = verify_gaps(
        pd.DataFrame(), pd.DataFrame(rows), load_remaining_gap_config()
    )
    assert gate["status"] == "not_filled" and not gate["actual_coverage_pass"]

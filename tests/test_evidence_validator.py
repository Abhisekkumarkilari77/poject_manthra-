import pandas as pd

from src.evaluation.evidence_validator import validate_gap6


def test_gap6_validator_recomputes_percentiles_from_per_flow_records(tmp_path):
    latency_rows = []
    flow_rows = []
    for experiment in ("E1", "E2", "E3", "E4", "E5", "E6"):
        for seed in (11, 22, 42):
            for strategy in ("always_on", "risk_triggered", "event_triggered"):
                latency_rows.append({
                    "experiment": experiment,
                    "seed": seed,
                    "strategy": strategy,
                    "shap_time_s": 0.003,
                    "pct_explained": 1.0,
                    "fidelity_gap": 0.1,
                    "latency_p50_ms": 6.0,
                    "latency_p95_ms": 6.0,
                    "latency_p99_ms": 6.0,
                    "total_latency_ms_per_flow": 6.0,
                    "latency_std_ms": 0.0,
                    "n_flows": 1,
                    "peak_mem_mb": 100.0,
                    "data_mode": "real",
                })
                flow_rows.append({
                    "experiment": experiment,
                    "seed": seed,
                    "explanation_method": strategy,
                    "sample_id": 1,
                    "model_inference_ms": 1.0,
                    "risk_calculation_ms": 2.0,
                    "shap_computation_ms": 3.0,
                    "total_latency_ms": 6.0,
                    "peak_memory_mb": 100.0,
                    "explained": True,
                    "data_mode": "real",
                    "memory_measurement": "sampled_process_rss",
                })

    latency_path = tmp_path / "latency.csv"
    flow_path = tmp_path / "flows.csv"
    pd.DataFrame(latency_rows).to_csv(latency_path, index=False)
    pd.DataFrame(flow_rows).to_csv(flow_path, index=False)
    assert validate_gap6(latency_path, flow_path) == []

    latency_rows[0]["latency_p95_ms"] = 7.0
    pd.DataFrame(latency_rows).to_csv(latency_path, index=False)
    issues = validate_gap6(latency_path, flow_path)
    assert any("latency_p95_ms disagrees with per-flow samples" in issue for issue in issues)

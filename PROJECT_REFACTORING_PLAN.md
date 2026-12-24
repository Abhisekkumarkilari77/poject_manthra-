# Refactoring plan and file record

The new study lives in `src/xids`. No older file was deleted or rewritten for it, so older results can still be checked. Older modules are outside the active run because they assume three datasets and frozen models.

**Restore point:** the project as it was before this work is stored in Git as `refs/backup/before-two-dataset`. It covers tracked files only.

| Area | Decision |
|---|---|
| Dataset loading | New adapters for two datasets, using the existing byte conversion |
| Features | New shared contract. The older feature sets mixed payload bytes with IP bytes |
| Classifiers | Baselines retrained. Older saved models use other features and cannot be reused |
| Preprocessing | New, fitted on source data only |
| Risk fusion, selective prediction | Not needed for the new objectives. Older code is kept |
| SHAP | New sampler that treats trees and networks the same way. The older one supports random forests only |
| Drift | Existing PSI reused. JS, KS, ADWIN and relation change added |
| Backend | None existed. FastAPI application added |
| Frontend | The older Streamlit demo needs Streamlit, which is not installed, and older models. Replaced by a dashboard served by the API |
| Notebooks, `models`, `experiments`, older `results` | Kept as history |

## File record

256 keep as history, not active, 16 new, 4 reuse unchanged.

| File | Action | Reason |
|---|---|---|
| `configs/gap1_bytes.yaml` | keep as history, not active | Earlier three-dataset study |
| `configs/phase1_open_gaps.yaml` | keep as history, not active | Earlier three-dataset study |
| `configs/xids.yaml` | new | Two-dataset study |
| `scripts/report_xids.py` | new | Two-dataset study |
| `scripts/run_gap1_bytes.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_phase1_bytes.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_phase1_gap2.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_xids.py` | new | Two-dataset study |
| `scripts/run_xids_ablation.py` | new | Two-dataset study |
| `scripts/run_xids_analysis.py` | new | Two-dataset study |
| `scripts/summarize_xids.py` | new | Two-dataset study |
| `src/data/ip_bytes.py` | reuse unchanged | CIC and UNSW byte conversion |
| `src/defense/size_consistency.py` | keep as history, not active | Earlier three-dataset study |
| `src/utils/label_vault.py` | reuse unchanged | Sealed labels and hash lock |
| `src/xids/__init__.py` | new | Two-dataset study |
| `src/xids/api.py` | new | Two-dataset study |
| `src/xids/dashboard.html` | new | Two-dataset study |
| `src/xids/data.py` | new | Two-dataset study |
| `src/xids/drift.py` | new | Two-dataset study |
| `src/xids/explain.py` | new | Two-dataset study |
| `src/xids/features.py` | new | Two-dataset study |
| `src/xids/models.py` | new | Two-dataset study |
| `tests/test_gap1_bytes.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_phase1_open_gaps.py` | keep as history, not active | Earlier three-dataset study |
| `tests/xids/__init__.py` | new | Two-dataset study |
| `tests/xids/test_xids.py` | new | Two-dataset study |
| `configs/constraints.yaml` | keep as history, not active | Earlier three-dataset study |
| `configs/dataset_config.yaml` | keep as history, not active | Earlier three-dataset study |
| `configs/experiment_config.yaml` | keep as history, not active | Earlier three-dataset study |
| `configs/feature_mapping.yaml` | keep as history, not active | Earlier three-dataset study |
| `configs/fewshot_gap1.yaml` | keep as history, not active | Earlier three-dataset study |
| `configs/hybrid/cohorts.json` | keep as history, not active | Earlier three-dataset study |
| `configs/joint_gap23.yaml` | keep as history, not active | Earlier three-dataset study |
| `configs/model_config.yaml` | keep as history, not active | Earlier three-dataset study |
| `configs/phase_4_6.yaml` | keep as history, not active | Earlier three-dataset study |
| `configs/remaining_gaps.yaml` | keep as history, not active | Earlier three-dataset study |
| `configs/track_b_features.yaml` | keep as history, not active | Earlier three-dataset study |
| `configs/unified_experiment.yaml` | keep as history, not active | Earlier three-dataset study |
| `configs/v9_config.yaml` | keep as history, not active | Earlier three-dataset study |
| `scripts/__init__.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/audit_gap8_archives.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/audit_hybrid_features.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/audit_original_archives.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/audit_research_evidence.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/build_common_features.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/build_output_notebook.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/build_unified_deliverables.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/build_version_notebooks.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/check_cohorts.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/check_outputs.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/csv_final_study.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/evaluate_proposed_gaps.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/evaluate_proposed_local_shap.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/evaluate_remaining_gaps.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/extract_uniform_pcaps.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/fix_gap1_advanced.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/fix_gap1_lodo.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/fix_gap5_500_pairs.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/freeze_e1_baseline.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/improve_gap2_dvpca.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/inventory_project.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/make_tables.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/prepare_proposed_replay.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/remediate_gap1_and_finalize.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/remediate_gap2_fusion.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/remediate_gap3_selective.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/remediate_gap5_shap.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/replay_explanations.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/report_proposed_gaps.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_all.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_classifier_feasibility.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_combined_hybrid.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_complete_pipeline.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_csv_gaps_completion.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_e1_class_weight_ablation.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_emergency_experiments.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_fewshot_gap1.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_final_gap_resolution_v9.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_final_resolution.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_gap1_final.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_gap1_v11.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_gap2_final.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_gap2_pca_residual.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_gap2_v2_cdf.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_gap3_conformal_pareto.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_gap3_final.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_gap4_final.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_gap5_calibrated_fidelity.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_gap5_final.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_gap5_mixed_fidelity.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_gap6_final.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_gap7_final.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_gap8_final.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_gap_evidence.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_hybrid_ablations.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_hybrid_feasibility.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_hybrid_gap2.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_hybrid_gap3.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_hybrid_gap4.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_hybrid_gap5.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_hybrid_gap6.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_hybrid_pipeline.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_joint_gap23.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_pair.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_phase2_baselines.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_phase2_error_analysis.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_phase3_initial_models.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_phase3_stability.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_phase3_tree_comparison.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_phase_4_6.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_proposed_gap1.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_protocol_experts_groupdro.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_replacement_classifier.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_s_hybrid.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_track_b_v3_pipeline.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_u_hybrid.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_unified_improvements.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_uniform_cic_crossday.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_uniform_inventory.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_v10_complete_evaluation.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/run_v9_complete_evaluation.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/smoke_test.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/v9_archive_check.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/v9_development.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/v9_evidence.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/v9_integrity.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/v9_mapping.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/v9_recover.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/v9_regression.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/v9_replay.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/v9_report.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/v9_source.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/v9_unsw.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/v9_unsw_development.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/v9_unsw_regression.py` | keep as history, not active | Earlier three-dataset study |
| `scripts/verify_hybrid_evidence.py` | keep as history, not active | Earlier three-dataset study |
| `src/__init__.py` | keep as history, not active | Earlier three-dataset study |
| `src/attacks/__init__.py` | keep as history, not active | Earlier three-dataset study |
| `src/attacks/attack_checkpoint.py` | keep as history, not active | Earlier three-dataset study |
| `src/attacks/attack_evaluation.py` | keep as history, not active | Earlier three-dataset study |
| `src/attacks/label_attack.py` | keep as history, not active | Earlier three-dataset study |
| `src/attacks/query_budget.py` | keep as history, not active | Earlier three-dataset study |
| `src/attacks/score_attack.py` | keep as history, not active | Earlier three-dataset study |
| `src/attacks/transfer_attack.py` | keep as history, not active | Earlier three-dataset study |
| `src/data/__init__.py` | keep as history, not active | Earlier three-dataset study |
| `src/data/alignment.py` | keep as history, not active | Earlier three-dataset study |
| `src/data/feature_mapping.py` | keep as history, not active | Earlier three-dataset study |
| `src/data/feature_mapping_cli.py` | keep as history, not active | Earlier three-dataset study |
| `src/data/ingestion.py` | keep as history, not active | Earlier three-dataset study |
| `src/data/pcap_inventory.py` | keep as history, not active | Earlier three-dataset study |
| `src/data/preprocessing.py` | keep as history, not active | Earlier three-dataset study |
| `src/data/stratified_sampling.py` | keep as history, not active | Earlier three-dataset study |
| `src/data/synthetic.py` | keep as history, not active | Earlier three-dataset study |
| `src/data/track_b_loader.py` | keep as history, not active | Earlier three-dataset study |
| `src/data/track_b_mapping.py` | keep as history, not active | Earlier three-dataset study |
| `src/data/track_b_validation.py` | keep as history, not active | Earlier three-dataset study |
| `src/data/uniform_ground_truth.py` | keep as history, not active | Earlier three-dataset study |
| `src/data/validation.py` | keep as history, not active | Earlier three-dataset study |
| `src/data/validation_cli.py` | keep as history, not active | Earlier three-dataset study |
| `src/defense/__init__.py` | keep as history, not active | Earlier three-dataset study |
| `src/defense/conformal_pareto_policy.py` | keep as history, not active | Earlier three-dataset study |
| `src/defense/conformal_sets.py` | keep as history, not active | Earlier three-dataset study |
| `src/defense/constraints.py` | keep as history, not active | Earlier three-dataset study |
| `src/defense/domain_score.py` | keep as history, not active | Earlier three-dataset study |
| `src/defense/joint_risk/__init__.py` | keep as history, not active | Earlier three-dataset study |
| `src/defense/joint_risk/adaptive_risk_gate.py` | keep as history, not active | Earlier three-dataset study |
| `src/defense/joint_risk/conditional_risk_heads.py` | keep as history, not active | Earlier three-dataset study |
| `src/defense/joint_risk/conformal_risk_control.py` | keep as history, not active | Earlier three-dataset study |
| `src/defense/joint_risk/exact_pareto.py` | keep as history, not active | Earlier three-dataset study |
| `src/defense/joint_risk/feasibility_certificate.py` | keep as history, not active | Earlier three-dataset study |
| `src/defense/joint_risk/group_dro_fusion.py` | keep as history, not active | Earlier three-dataset study |
| `src/defense/joint_risk/joint_loss.py` | keep as history, not active | Earlier three-dataset study |
| `src/defense/joint_risk/joint_risk_pipeline.py` | keep as history, not active | Earlier three-dataset study |
| `src/defense/joint_risk/multiview_consistency.py` | keep as history, not active | Earlier three-dataset study |
| `src/defense/joint_risk/pairwise_ranking.py` | keep as history, not active | Earlier three-dataset study |
| `src/defense/joint_risk/specialist_verifier.py` | keep as history, not active | Earlier three-dataset study |
| `src/defense/pareto_optimizer.py` | keep as history, not active | Earlier three-dataset study |
| `src/defense/pca_consistency.py` | keep as history, not active | Earlier three-dataset study |
| `src/defense/residual_fusion.py` | keep as history, not active | Earlier three-dataset study |
| `src/defense/risk_fusion.py` | keep as history, not active | Earlier three-dataset study |
| `src/defense/selective_gate.py` | keep as history, not active | Earlier three-dataset study |
| `src/defense/selective_policies.py` | keep as history, not active | Earlier three-dataset study |
| `src/defense/soft_consistency.py` | keep as history, not active | Earlier three-dataset study |
| `src/defense/uncertainty.py` | keep as history, not active | Earlier three-dataset study |
| `src/evaluation/__init__.py` | keep as history, not active | Earlier three-dataset study |
| `src/evaluation/ablation.py` | keep as history, not active | Earlier three-dataset study |
| `src/evaluation/cohort_evidence.py` | keep as history, not active | Earlier three-dataset study |
| `src/evaluation/evidence_validator.py` | keep as history, not active | Earlier three-dataset study |
| `src/evaluation/hypothesis_checks.py` | keep as history, not active | Earlier three-dataset study |
| `src/evaluation/latency_profiler.py` | keep as history, not active | Earlier three-dataset study |
| `src/evaluation/metrics.py` | keep as history, not active | Earlier three-dataset study |
| `src/evaluation/phase_gates.py` | keep as history, not active | Earlier three-dataset study |
| `src/evaluation/plotting.py` | keep as history, not active | Earlier three-dataset study |
| `src/evaluation/remaining_gap_gate.py` | keep as history, not active | Earlier three-dataset study |
| `src/evaluation/remaining_replay.py` | keep as history, not active | Earlier three-dataset study |
| `src/evaluation/replay.py` | keep as history, not active | Earlier three-dataset study |
| `src/evaluation/statistical_tests.py` | keep as history, not active | Earlier three-dataset study |
| `src/evaluation/statistical_validation.py` | keep as history, not active | Earlier three-dataset study |
| `src/explainability/__init__.py` | keep as history, not active | Earlier three-dataset study |
| `src/explainability/cohort_builder.py` | keep as history, not active | Earlier three-dataset study |
| `src/explainability/conditional_separation.py` | keep as history, not active | Earlier three-dataset study |
| `src/explainability/explanation_trigger.py` | keep as history, not active | Earlier three-dataset study |
| `src/explainability/normalized_fidelity.py` | keep as history, not active | Earlier three-dataset study |
| `src/explainability/reliability.py` | keep as history, not active | Earlier three-dataset study |
| `src/explainability/shap_conditions.py` | keep as history, not active | Earlier three-dataset study |
| `src/explainability/shap_explainer.py` | keep as history, not active | Earlier three-dataset study |
| `src/explainability/shap_pairing.py` | keep as history, not active | Earlier three-dataset study |
| `src/features/harmonized_features.py` | keep as history, not active | Earlier three-dataset study |
| `src/features/scale_free_features.py` | keep as history, not active | Earlier three-dataset study |
| `src/hybrid/__init__.py` | keep as history, not active | Earlier three-dataset study |
| `src/hybrid/adaptation.py` | keep as history, not active | Earlier three-dataset study |
| `src/hybrid/baseline.py` | keep as history, not active | Earlier three-dataset study |
| `src/hybrid/contrasts.py` | keep as history, not active | Earlier three-dataset study |
| `src/hybrid/data.py` | keep as history, not active | Earlier three-dataset study |
| `src/hybrid/downstream.py` | keep as history, not active | Earlier three-dataset study |
| `src/hybrid/evaluation.py` | keep as history, not active | Earlier three-dataset study |
| `src/hybrid/experiment.py` | keep as history, not active | Earlier three-dataset study |
| `src/hybrid/models.py` | keep as history, not active | Earlier three-dataset study |
| `src/hybrid/training.py` | keep as history, not active | Earlier three-dataset study |
| `src/hybrid/verification.py` | keep as history, not active | Earlier three-dataset study |
| `src/models/__init__.py` | keep as history, not active | Earlier three-dataset study |
| `src/models/baselines.py` | keep as history, not active | Earlier three-dataset study |
| `src/models/calibration.py` | keep as history, not active | Earlier three-dataset study |
| `src/models/dl_models.py` | keep as history, not active | Earlier three-dataset study |
| `src/models/ensemble.py` | keep as history, not active | Earlier three-dataset study |
| `src/models/group_dro.py` | keep as history, not active | Earlier three-dataset study |
| `src/models/protocol_experts.py` | keep as history, not active | Earlier three-dataset study |
| `src/models/random_forest.py` | keep as history, not active | Earlier three-dataset study |
| `src/monitoring/__init__.py` | keep as history, not active | Earlier three-dataset study |
| `src/monitoring/population_drift.py` | reuse unchanged | PSI |
| `src/proposed/__init__.py` | keep as history, not active | Earlier three-dataset study |
| `src/proposed/flows.py` | keep as history, not active | Earlier three-dataset study |
| `src/proposed/risk.py` | keep as history, not active | Earlier three-dataset study |
| `src/qacs.py` | keep as history, not active | Earlier three-dataset study |
| `src/utils/__init__.py` | keep as history, not active | Earlier three-dataset study |
| `src/utils/experiment_manifest.py` | keep as history, not active | Earlier three-dataset study |
| `src/utils/io.py` | keep as history, not active | Earlier three-dataset study |
| `src/utils/leakage.py` | reuse unchanged | Leakage errors |
| `src/utils/run_evidence.py` | keep as history, not active | Earlier three-dataset study |
| `src/utils/seed.py` | keep as history, not active | Earlier three-dataset study |
| `tests/__init__.py` | keep as history, not active | Earlier three-dataset study |
| `tests/hybrid/test_hybrid.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_attack_accounting.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_attacks_and_xai.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_audit_fixes.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_class_weight_ablation.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_cohort_evidence.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_conformal_pareto.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_directional_scope.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_evidence_validator.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_fewshot_gap1.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_final_gap_resolution_v9.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_final_gate.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_gap6_gap7_contracts.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_gap_evidence.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_ingestion.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_joint_gap23.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_latency_percentiles.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_leakage_and_mapping.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_mixed_fidelity.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_pca_residual.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_phase2_baselines.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_phase3_initial_models.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_phase3_stability.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_phase3_tree_comparison.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_phase_4_6.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_proposed_gaps.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_qacs_and_defense.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_query_budget.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_remaining_gap_gate.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_remaining_gaps.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_remediated_gaps_v2.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_replacement_classifier.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_shap_conditions.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_track_b_v3.py` | keep as history, not active | Earlier three-dataset study |
| `tests/test_uniform_pipeline.py` | keep as history, not active | Earlier three-dataset study |

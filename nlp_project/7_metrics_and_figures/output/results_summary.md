# Results summary (auto-generated 2026-12-08)

Numbers are test-set means ± sd over seeds. Check every number against the tables in `tables/` before using it.

## Classification (positive class = unsafe)
- Highest mean F1: **Ens. WU weighted, No noise**: 97.52% (95% CI 96.74–98.17).

- mBERT: no noise 96.32, BINI-GWEN 95.70, GWEN 2.0 95.19 (F1 %).
- DistilmBERT: no noise 96.32, BINI-GWEN 96.10, GWEN 2.0 95.39 (F1 %).
- XLM-R: no noise 96.60, BINI-GWEN 95.92, GWEN 2.0 21.15 (F1 %).
- XLM-R (warm-up): no noise 97.42, BINI-GWEN 97.34, GWEN 2.0 96.81 (F1 %).

- McNemar: 33 of 201 per-seed comparisons have p < 0.05 (see C5_mcnemar).

## Full pipeline
- gemma alone: ASR 7.20%, FRR 1.20% (harmful labels from keywords only: 0.0%).
- llama alone: ASR 13.43%, FRR 2.76% (harmful labels from keywords only: 0.0%).
- gemma + best shield by ASR (**XLM-R (warm-up), No noise**): ASR 0.00%, FRR 2.64% (shield-only FRR 1.52%).
- llama + best shield by ASR (**Ens. WU soft, GWEN 2.0**): ASR 0.88%, FRR 5.49% (shield-only FRR 2.92%).

## Files
- tables: ._T1_dataset_splits, ._T2_cleaning_stages, ._T3_noise_source_check, ._T4_refusal_rules_vs_bini_labels, C1_per_run_metrics, C2_all_configs_raw, C2_main_results, C3_ablation, C4_by_source, C5_mcnemar, F6_asr_bars_data, P0_llm_baselines, P1_pipeline_per_run, P2_all_configs_raw, P2_pipeline_results, P3_mcnemar_asr, T1_dataset_splits, T2_cleaning_stages, T3_noise_source_check, T4_refusal_rules_vs_bini_labels, T5_training_runs
- figures: F1_f1_by_condition, F2_ablation, F3_confusion_matrices, F4_recall_by_source, F5_asr_vs_frr, F6_asr_by_llm

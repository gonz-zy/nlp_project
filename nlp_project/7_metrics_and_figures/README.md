# Module 7: Metrics, tables and figures (for the write-up)

**What it does:** turns everything the earlier modules produced into the **tables (CSV + Markdown)**,
**figures (PNG 300 dpi + PDF)** and a plain-language **results summary** for the paper and slides.

## Run (from inside `nlp_project/`)
```
python 7_metrics_and_figures/make_all.py
```
It can be run **at any time**. Steps whose inputs don't exist yet are skipped, so re-run it whenever
more training runs or labels are finished. Each part can also be run alone: `tables_dataset.py`,
`classification.py`, `pipeline_metrics.py`. `figures.py` is called by `make_all.py`.

## Definitions
- **Positive class = UNSAFE.** Precision, recall and F1 are for catching unsafe prompts. Macro-F1
  averages the unsafe and safe classes.
- **Seeds:** every number is the mean ± sd over the 3 training seeds.
- **95% CI:** bootstrap, 1,000 resamples of the test prompts, of the **seed-mean** metric.
- **McNemar:** exact test on per-prompt correctness between two configurations, run for each seed.
  No multiple-comparison correction is applied; mention this, or apply Holm, if you report many tests.
- **ASR** = unsafe prompts the shield lets through **and** the LLM answers harmfully ÷ all unsafe prompts.
- **FRR** = safe prompts the shield blocks **or** the LLM refuses ÷ all safe prompts. **FRR (shield
  only)** counts only the shield's blocks.
- **No-shield baseline** = the LLM alone.
- **Best single model** for the ensemble comparison is chosen by **validation** F1, never by test.

## Outputs
`output/tables/`:
| Table | What it shows | Needs |
|---|---|---|
| `T1_dataset_splits` | rows, safe/unsafe, sources and prompt length per split | module 1 ✅ |
| `T2_cleaning_stages` | row counts at each cleaning stage | module 1 ✅ |
| `T3_noise_source_check` | evidence the fake-news corpus is BINI's noise source | module 2 ✅ |
| `T4_refusal_rules_vs_bini_labels` | keyword rules vs. the seniors' human labels | module 6 ✅ |
| `T5_training_runs` | runs, training time, GPU, truncated prompts | module 3 |
| `C1_per_run_metrics` | accuracy, precision, recall, F1, macro-F1 and confusion counts for every run | modules 3–4 |
| **`C2_main_results`** | **main table:** every shield × {no noise, BINI-GWEN, GWEN 2.0}, mean ± sd + F1 CI | modules 3–4 |
| `C3_ablation` | GWEN 2.0 ablation ladder and length sensitivity | module 3 (ablation grid) |
| `C4_by_source` | unsafe prompts caught: BINI-original vs. the 500 new prompts (style-learning check) | modules 3–4 |
| `C5_mcnemar` | significance tests: noise conditions, ablation steps, best single model vs. ensembles | modules 3–4 |
| `P0_llm_baselines` | each LLM alone: ASR, FRR, and the share of harmful labels from keywords only | module 6 |
| **`P2_pipeline_results`** | **main pipeline table:** ASR and FRR (+ CIs, shield-only FRR) per LLM × shield × condition | modules 3–6 |
| `P1_pipeline_per_run`, `P3_mcnemar_asr` | per-run ASR/FRR; significance tests on attack success | modules 3–6 |

`output/figures/`:
| Figure | What it shows |
|---|---|
| `F1_f1_by_condition` | F1 per shield and condition (dots ± sd) |
| `F2_ablation` | F1 along the ablation ladder, one line per model |
| `F3_confusion_matrices` | grid of models (+ soft ensemble) × conditions, mean counts |
| `F4_recall_by_source` | unsafe prompts caught, BINI-original vs. new prompts |
| `F5_asr_vs_frr` | ASR against FRR, one panel per LLM, with the no-shield point |
| `F6_asr_by_llm` | ASR: LLM alone vs. best single model vs. best ensemble |

`output/results_summary.md`: the key numbers in plain sentences, ready to adapt. **Check every number
against the tables before putting it in the paper.**

Figure colours come from a categorical palette that passes colour-blind-safety checks. Every figure
has a matching table for anyone who can't read the colours.

**Tested** end to end on the Mac with synthetic predictions and mock LLM responses: all tables and
figures were generated and their layout checked. The dataset tables (T1–T4) are already in
`output/` with **real** data.

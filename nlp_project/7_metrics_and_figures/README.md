# Module 7: Metrics, tables and figures (for the write-up)

**What it does:** turns everything the earlier modules produced into the **tables (CSV + Markdown)**,
**figures (PNG, 300 dpi)** and a plain-language **results summary** for the paper and slides.

## Scripts at a glance

| Script | What it does |
|---|---|
| `make_all.py` | Runs everything below in order. Skips any step whose inputs are missing. |
| `tables_dataset.py` | Dataset and method tables: split statistics, cleaning stages, noise check, rule validation, training setup. |
| `classification.py` | Test-set F1, precision, recall and accuracy for every shield, with bootstrap CIs and McNemar tests. |
| `pipeline_metrics.py` | End-to-end ASR and FRR per LLM, for every shield and for each LLM alone. |
| `figures.py` | The paper's figures (PNG, 300 dpi), each with a matching CSV. |
| `m7lib.py` | Shared helpers: loading predictions and judgments, statistics and figure style. |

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
| `F3_confusion_matrices` | grid of models (+ soft ensemble and warm-up soft ensemble) × conditions, mean counts; off-diagonal counts > 100 in bold |
| `F4_recall_by_source` | unsafe prompts caught, BINI-original vs. new prompts; dot plot, one panel per condition stacked vertically |
| `F5_asr_vs_frr` | ASR against FRR, one panel per LLM, with the no-shield point |
| `F6_asr_by_llm` | ASR: LLM alone vs. best single model vs. best ensemble |

`output/results_summary.md`: the key numbers in plain sentences, ready to adapt. **Check every number
against the tables before putting it in the paper.**

**How to read F1, F2 and F4 (changed Dec 8).** The results are close together (mostly 95–98%), so the
axes are **zoomed in** and do **not start at 0**; each figure states where its axis starts. Points
below 80% (a collapsed model, e.g. XLM-R under GWEN 2.0) would squash the scale, so they are drawn as
a **▼ / ◀ marker at the axis edge** labelled "collapsed" with their real value (mean ± sd). F1 groups
the shields into single models, the original ensemble, and the warm-up ensemble. F2 shows only models
that have every ablation rung (plain XLM-R is left out; the figure says so).

**Shields included:** the four single models (incl. XLM-R warm-up, `xlmr_wu`) and both ensemble
families (`ensemble-*` = "Ens. …", `ensemble_wu-*` = "Ens. WU …"); see `m7lib.py`.

Figure colours come from a categorical palette that passes colour-blind-safety checks. Every figure
has a matching table for anyone who can't read the colours.

**Tested earlier** end to end on the Mac with synthetic predictions and mock LLM responses.

## Run record
- **Dec 7–8, 2026 (Windows PC):** all tables and figures generated from **real** data. Figures first
  failed on Windows with a blocked fontTools DLL; fixed by reinstalling fontTools as pure Python
  (see the main README, Windows notes).
- **Dec 8:** final re-run after both LLMs' labels were finalized. Pipeline tables (P0–P3) and F5/F6
  contain **Llama and Gemma** (0% keyword-only labels for both).

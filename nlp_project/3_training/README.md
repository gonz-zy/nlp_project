# Module 3: Training the classifiers (MALOI)

**What it does:** fine-tunes mBERT, DistilmBERT and XLM-RoBERTa to label prompts SAFE or UNSAFE,
under each noise condition and seed. It saves the per-prompt probabilities on val and test, which
modules 4 and 7 use. Models are **not** saved by default because they are large; set
`paths.checkpoint_dir` in `config.yaml` to a local folder outside Google Drive if you want them.

## Scripts at a glance

| Script | What it does |
|---|---|
| `train.py` | Trains one model under one condition and one seed, then writes its val and test predictions and a row in `runs.csv`. |
| `run_grid.py` | Runs many trainings in a row (the main grid or the ablation). Skips finished runs, so it is safe to stop and restart. |

## How it works
- **Data:** `1_dataset/output/train.csv` (noised per the condition), plus `val.csv` and `test.csv`,
  which are never noised.
- **Target:** class 1 = UNSAFE (`safe == 0`). The output `p_unsafe` is the softmax probability of
  UNSAFE, and `pred_safe = 1` if `p_unsafe < 0.5`.
- **Hyperparameters** (from `config.yaml`, matching BINI's `classifier_training.py`):
  - 5 epochs, batch size 8, learning rate 3e-5
  - AdamW with weight decay 0 (= Adam), constant learning rate. BINI's code used
    `AdamWeightDecay(3e-5)`, whose default decay is 0, with no schedule.
  - `max_length` 512. BINI **dropped** prompts longer than 512 tokens; we **truncate** them, so no test
    prompt is lost. `runs.csv` records how many were truncated.
  - Evaluates the **last** epoch, as BINI did. Set `eval_checkpoint: best_val` to use the best
    validation epoch instead.
  - bf16 on GPUs that support it, otherwise fp16 on CUDA, otherwise fp32.
- **Seeds:** 1, 2, 3. Each seed changes model initialisation, batch order and the GWEN 2.0 noise
  (noise seed = `seed*1000 + epoch`). Static noise (`bini`, `abl_randpos`) uses seed 42 for every run.

## Conditions (`config.yaml → conditions`)
| Condition | Noise | Positions | Words | Regenerated each epoch? | Grid |
|---|---|---|---|---|---|
| `none` | none | – | – | – | main |
| `bini` | BINI-GWEN (static file from module 2) | end | 10 | no | main |
| `gwen2` | **GWEN 2.0 (full)** | random | 5/10/20, chosen per prompt | yes | main |
| `abl_randpos` | ablation step 1 | random | 10 | no | ablation |
| `abl_randpos_epoch` | ablation step 2 | random | 10 | yes | ablation |
| `gwen2_len5`, `gwen2_len20` | length sensitivity | random | 5 or 20 | yes | ablation |

## Models (`config.yaml → models`)
| Key | Hugging Face model | Notes |
|---|---|---|
| `mbert` | bert-base-multilingual-uncased | as BINI |
| `distilmbert` | distilbert-base-multilingual-cased | as BINI |
| `xlmr` | FacebookAI/xlm-roberta-base | as BINI (constant learning rate) |
| `xlmr_wu` | FacebookAI/xlm-roberta-base | **added Dec 7**: same as `xlmr` except a 10% linear warm-up, then linear decay |

**Why `xlmr_wu` exists.** With BINI's settings (constant LR 3e-5, no warm-up), plain XLM-R
**collapsed under GWEN 2.0 on all 3 seeds**: each run ended predicting a single class for every
prompt (test F1 21.15 ± 36.63; two seeds predicted everything safe, one everything unsafe). XLM-R is
known to be unstable without warm-up. `config.yaml → model_overrides` changes only this one model:
```yaml
model_overrides:
  xlmr_wu: {lr_schedule: linear, warmup_ratio: 0.1}
```
Plain `xlmr` is kept in the results as BINI's setting; `xlmr_wu` is reported next to it (test F1
97.42 / 97.34 / 96.81 for no noise / BINI-GWEN / GWEN 2.0). Report both, and say the warm-up was a
change from BINI.

**The ablation ladder** changes one factor at a time:
`bini` → `abl_randpos` (+ random positions) → `abl_randpos_epoch` (+ regenerate every epoch) →
`gwen2` (+ variable length). `gwen2_len5` and `gwen2_len20` show the effect of a fixed short or long
noise length.

## Run (from inside `nlp_project/`)
```
python 3_training/run_grid.py --dry-run          # list runs
python 3_training/run_grid.py --time-one         # 1 run to measure time -> check runs.csv
python 3_training/run_grid.py --grid main        # 27 runs (3 models x 3 conditions x 3 seeds)
python 3_training/run_grid.py --grid ablation    # 36 more runs (or add --models mbert to save time)
python 3_training/run_grid.py --smoke            # 1-minute test with a tiny model, on any machine
```
Finished runs are **skipped**, so you can stop with Ctrl+C and restart at any time. A run that was
interrupted midway starts over.

**Time:** about 5–15 minutes per run on an RTX 5070-class GPU, and slower on a free Colab T4. Do
`--time-one` first and multiply. If time is short, drop the ablation, or run it on one model only.

## What was actually run (Dec 7, 2026, Windows PC, NVIDIA RTX 5070, bf16)
**72 runs** in total, all recorded in `output/runs.csv`:
| Model | Conditions | Runs | Mean time per run |
|---|---|---|---|
| mBERT | all 7 (main + ablation) | 21 | 7.5 min |
| DistilmBERT | all 7 | 21 | 4.7 min |
| XLM-R | main 3 only (`none`, `bini`, `gwen2`) | 9 | 9.0 min |
| XLM-R warm-up | all 7 | 21 | 9.0 min |

- The ablation was run on **mBERT, DistilmBERT and XLM-R warm-up**; plain XLM-R was not run in the
  ablation because it had already collapsed under GWEN 2.0.
- 60–66 test prompts were longer than 512 tokens and were **truncated** (see `T5_training_runs`).
- One outlier: XLM-R warm-up `gwen2_len20` has F1 89.05 ± 10.98 because of one weak seed. Report it,
  don't drop it.

**No GPU?** On Google Colab, choose Runtime → GPU, mount Drive, `cd` into `nlp_project`, run
`pip install -r requirements.txt`, then use the same commands. Colab sessions disconnect, but the
skip-finished-runs behaviour lets you resume.

## Outputs (`output/`)
| File | Contents | Used by |
|---|---|---|
| `predictions/{model}__{condition}__seed{n}__{val,test}.csv` | `id`, `safe` (true label), `p_unsafe`, `pred_safe` | modules 4 and 7 |
| `runs.csv` | one row per run: config, validation F1 per epoch, truncation counts, training time, GPU, versions | module 7 (time and setup table) |
| `smoke_predictions/`, `smoke_runs.csv` | smoke-test output only; ignored by later modules | – |

**Tested earlier on the Mac** (Dec 7) on CPU: all 7 conditions run end to end. Real DistilmBERT on 400 rows
reached validation F1 0.85 in 2 epochs. Static noise is identical across epochs, GWEN 2.0 noise
changes every epoch, and the correct number of words is added.

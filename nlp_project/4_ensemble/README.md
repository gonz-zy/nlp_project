# Module 4: Ensemble

**What it does:** combines mBERT, DistilmBERT and XLM-R into one shield **without retraining**,
using the probabilities module 3 saved. It is BINI's recommendation 3, which they skipped because
of compute cost.

## Scripts at a glance

| Script | What it does |
|---|---|
| `ensemble.py` | Applies the four rules (soft, majority, weighted, tuned threshold) for each condition and seed, for both families (Ens. and Ens. WU). |

## How it works
Members are combined only within the **same condition and seed**, e.g. the three `gwen2` seed-1
models, so each ensemble is compared fairly with its own members.

| Rule | Decision | Notes |
|---|---|---|
| `soft` | mean P(unsafe) ≥ 0.5 | soft voting |
| `majority` | at least 2 of 3 members say unsafe | hard voting; `p_unsafe` = share of votes |
| `weighted` | weighted mean P(unsafe) ≥ 0.5 | weights = each member's **validation** F1, normalised |
| `soft_tuned` | mean P(unsafe) ≥ t | t is chosen from 0.05–0.95 to maximise **validation** F1, then applied unchanged to test |

Test data is never used to choose weights or thresholds. `output/ensemble_info.csv` records the
weights and thresholds that were used.

## Two ensemble families
| Family (`--name`) | Members (`--members`) | Conditions | Prediction files |
|---|---|---|---|
| `ensemble` (default) | mBERT + DistilmBERT + XLM-R (`config.yaml → ensemble.members`) | main 3 (plain XLM-R has no ablation runs) | 4 rules × 3 conditions × 3 seeds × {val, test} = 72 |
| `ensemble_wu` (**added Dec 7**) | mBERT + DistilmBERT + **XLM-R warm-up** | all 7 | 4 rules × 7 × 3 × 2 = 168 |

The warm-up family exists because plain XLM-R collapsed under GWEN 2.0 (see `3_training`), which
drags the original ensemble down in that condition. In module 7 tables the shields are labelled
"Ens. soft" … and "Ens. WU soft" ….

## Run (from inside `nlp_project/`)
```
python 4_ensemble/ensemble.py                                                         # original family
python 4_ensemble/ensemble.py --members mbert,distilmbert,xlmr_wu --name ensemble_wu  # warm-up family
```
- `--members`: comma-separated list of module-3 model keys (default: `config.yaml → ensemble.members`).
- `--name`: prefix of the output files (default `ensemble`).

Run it after module 3. It combines whatever (condition, seed) groups have all the members, so it
can be re-run as more training runs finish. Both commands were run on Dec 7; they take seconds.

## Input
`3_training/output/predictions/*.csv`

## Outputs (`output/`)
| File | Contents | Used by |
|---|---|---|
| `predictions/{name}-{rule}__{condition}__seed{n}__{val,test}.csv` | same format as module 3: `id`, `safe`, `p_unsafe`, `pred_safe` | module 7 (as more shields) |
| `ensemble_info.csv`, `ensemble_wu_info.csv` | threshold and member weights per condition × seed × rule | write-up |

**Tested earlier** on synthetic predictions for the full val and test sets (3 models × 7 conditions × 3
seeds): it wrote 168 files, with weights and tuned thresholds as expected.

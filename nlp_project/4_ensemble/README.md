# Module 4: Ensemble

**What it does:** combines mBERT, DistilmBERT and XLM-R into one shield **without retraining**,
using the probabilities module 3 saved. It is BINI's recommendation 3, which they skipped because
of compute cost.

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

## Run (from inside `nlp_project/`)
```
python 4_ensemble/ensemble.py
```
Run it after module 3. It combines whatever (condition, seed) groups have all three members, so it
can be re-run as more training runs finish.

## Input
`3_training/output/predictions/*.csv`

## Outputs (`output/`)
| File | Contents | Used by |
|---|---|---|
| `predictions/ensemble-{rule}__{condition}__seed{n}__{val,test}.csv` | same format as module 3: `id`, `safe`, `p_unsafe`, `pred_safe` | module 7 (as more shields) |
| `ensemble_info.csv` | threshold and member weights per condition × seed × rule | write-up |

**Tested** on synthetic predictions for the full val and test sets (3 models × 7 conditions × 3
seeds): it wrote 168 files, with weights and tuned thresholds as expected.

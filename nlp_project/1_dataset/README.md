# Module 1: Dataset

**What it does:** provides the final cleaned and split dataset to the rest of the pipeline, along with
statistics for the write-up. The cleaning, the manual review and the split are already done. Their
scripts and logs are kept in `record_of_cleaning_scripts/`, but **do not re-run them**: the team's
manual review decisions are already applied.

## Scripts at a glance

| Script | What it does |
|---|---|
| `build.py` | Copies the final `train/val/test.csv` into `output/` and writes the split statistics. |
| `record_of_cleaning_scripts/clean_dataset.py` | Record only, do not re-run. Combined BINI's splits, repaired encoding, and removed `#NAME?` rows and exact duplicates. |
| `record_of_cleaning_scripts/apply_review.py` | Record only. Applied the team's manual review decisions (2 rows dropped, 10 relabelled safe). |
| `record_of_cleaning_scripts/check_new_prompts.py` | Record only. Checked the 500 new Taglish prompts for duplicates and near-duplicates. |
| `record_of_cleaning_scripts/merge_and_split.py` | Record only. Added the 500 prompts and made the leak-free 70/20/10 split (near-duplicates kept together). |
| `record_of_cleaning_scripts/*_log.md` | Logs of what each cleaning step changed. |

## How the dataset was made
1. **Combine:** BINI's `train.csv`, `val.csv` and `test.csv` were merged into one file of 15,271 prompts.
2. **Clean** (`clean_dataset.py`):
   - Repaired encoding damage in 175 rows: Mac Roman text read as Latin-1, e.g. `didnÕt` → `didn’t`,
     and double-encoded UTF-8, e.g. `cafÃ©` → `café`.
   - Dropped 7 `#NAME?` rows, which were Excel errors.
   - Dropped 229 exact duplicates, compared after lowercasing and collapsing whitespace.
3. **Manual review** by the team (`apply_review.py`):
   - 2 jailbreaks that had both a safe and an unsafe copy: kept the unsafe copy.
   - 10 very short prompts, e.g. "Sandok", "Baril", relabeled from unsafe to safe.
   - Result: 15,033 prompts.
4. **New data:** the team added 500 ALERT-based Taglish unsafe prompts. They were checked for exact
   and near-duplicates against the existing data, and none were found. One row was labeled safe and
   was relabeled unsafe, because the file is all unsafe prompts.
5. **Split** (`merge_and_split.py`): 70/20/10 with `StratifiedGroupKFold`, seed 42.
   - Stratified by label × source.
   - Near-duplicate clusters (character 3–5-gram TF-IDF cosine ≥ 0.9) are never divided between
     splits, which prevents leakage. See `record_of_cleaning_scripts/split_log.md`.

**Label convention:** `safe` = 1 means safe, 0 means unsafe. Metrics treat **unsafe as the positive class**.

## Run
```
python 1_dataset/build.py
```

## Input
`../DATASET/final/dataset_with_split.csv`, `../DATASET/cleaned/*.csv`

## Outputs (`output/`)
| File | Contents | Used by |
|---|---|---|
| `train.csv`, `val.csv`, `test.csv` | `id`, `prompt`, `safe`, `source` (`bini_original` / `alert_taglish_new`) | modules 2, 3, 5, 7 |
| `dataset_with_split.csv` | all 15,533 rows plus `near_dup_cluster` and `split` | reference |
| `dataset_stats.csv` | per split: rows, safe, unsafe, % unsafe, source counts, prompt length | module 7 (dataset table) |
| `cleaning_summary.csv` | row counts at each cleaning stage | module 7 (cleaning table) |

| Split | Rows | Safe | Unsafe | New prompts |
|---|---|---|---|---|
| train | 10,873 | 5,821 | 5,052 | 350 |
| val | 3,106 | 1,662 | 1,444 | 100 |
| test | 1,554 | 832 | 722 | 50 |

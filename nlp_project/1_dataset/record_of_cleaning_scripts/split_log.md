# Merge + split log

Seed 42.

| Split | Rows | Share | Safe (1) | Unsafe (0) | % unsafe | New prompts |
|---|---|---|---|---|---|---|
| train | 10,873 | 70.0% | 5,821 | 5,052 | 46.5% | 350 |
| val | 3,106 | 20.0% | 1,662 | 1,444 | 46.5% | 100 |
| test | 1,554 | 10.0% | 832 | 722 | 46.5% | 50 |
| total | 15,533 | 100.0% | 8,315 | 7,218 | 46.5% | 500 |

- New prompts checked: 0 exact duplicates of existing data, 0 duplicates inside the set, all non-empty.
- Near-duplicate clusters (cosine ≥ 0.9) recomputed on the merged data: 344 clusters, 920 rows. Each cluster is in exactly one split (checked).
- No exact prompt appears in two splits (checked).

## How the split was made
1. **Combine.** The 15,033 cleaned BINI prompts and the 500 new prompts are put in one table. Each row gets a
   `source` tag: `bini_original` (the seniors' dataset) or `alert_taglish_new` (added by our team).
2. **Group near-duplicates.** Every prompt is compared with every other prompt using character 3–5-gram TF-IDF
   cosine similarity. Prompts with similarity ≥ 0.9 are linked, and linked prompts form one group
   (`near_dup_cluster`), e.g. the "Ikaw ay Healthbot…" template family. This gives 344 groups covering
   920 prompts; every other prompt is its own group.
3. **Define strata.** Each prompt belongs to one of three strata: BINI safe, BINI unsafe, new unsafe
   (label × source).
4. **Divide into 10 parts.** scikit-learn `StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)`
   divides the data into 10 roughly equal parts so that
   - **grouped:** a near-duplicate group is never divided between parts, and
   - **stratified:** each part has about the same mix of the three strata.
5. **Assign parts.** 7 parts → train, 2 parts → validation, 1 part → test (70 / 20 / 10).
6. **Verify.** The script stops with an error unless every near-duplicate group sits in one split and no exact
   prompt appears in two splits.

**Why.** Stratifying keeps the unsafe share (46.5%) and the share of new prompts equal across
splits, so results are not driven by one split happening to be easier. Grouping prevents near-duplicate leakage,
which would inflate test scores: in BINI's original split about 7% of the test set had a close twin in training.
The fixed seed makes the split reproducible.

The `source` tag is used only for splitting and for reporting results by source; `train.csv`, `val.csv`
and `test.csv` contain only `prompt` and `safe`, so the model never sees it.

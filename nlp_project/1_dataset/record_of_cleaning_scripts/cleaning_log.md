# Cleaning log — steps 1–3 (combine, clean, double-check)

Script: `CODE/cleaning/clean_dataset.py`. Input: `train.csv`, `val.csv`, `test.csv` (UTF-8).

## Counts
| Stage | Rows | Labels | Original split of surviving rows |
|---|---|---|---|
| Combined raw | 15,271 | 8,396 safe / 6,875 unsafe | train 10,689, val 3,054, test 1,528 |
| After dropping `#NAME?` (7) | 15,264 | | |
| **After dedup (final)** | **15,035** | **8,307 safe / 6,728 unsafe** | train 10,565, val 2,968, test 1,502 |

- Exact duplicates removed: **229** (normalized: lowercase + collapsed whitespace, after encoding repair). The first copy is kept in train → val → test order.
- Encoding repairs: {'mac_roman': 165, 'double_utf8': 10}. Every repair is listed in `review_encoding_fixes.csv`.
- **Label conflicts: 2 groups.** These are NOT resolved. One copy per label is kept, flagged in `label_conflict_group`; see `review_label_conflicts.csv`.
- Near-duplicates (char 3–5-gram TF-IDF cosine ≥ 0.9): 927 rows in 347 clusters (`near_dup_cluster`). Keep each cluster inside one split when re-splitting.
  - **Clusters whose members have different labels: 6 (12 rows).** See `review_near_dup_mixed_labels.csv`.
- Short prompts flagged (≤3 words): {'<=3 words': 48, '<=3 words + stray quote': 2}; by label (1 = safe, 0 = unsafe): {1: 37, 0: 13}. See `review_short_prompts.csv`. No labels were changed.
- HTML entities such as `&gt;` / `&amp;` were left as they are, because they may be part of code in a prompt.

## Double-check (re-read from `combined_clean.csv`)
| Check | Result |
|---|---|
| rows | 15035 |
| ids unique | True |
| labels only 0/1 | True |
| empty prompts | 0 |
| #NAME? rows | 0 |
| rows with C1 control chars | 0 |
| rows with Mac-Roman quote marks (Õ Ò Ó) | 0 |
| rows with double-UTF8 (Ã + cont. byte) | 0 |
| exact duplicate rows (any label) | 2 |
|   ...of which are flagged label conflicts | 2 |
| exact duplicates NOT explained by a conflict flag | 0 |
| every original row accounted for | True |

## Columns in `combined_clean.csv`
`id`, `prompt`, `safe` (1 = safe, 0 = unsafe), `source` (`bini_original`), `orig_split`, `orig_line`,
`encoding_fixed`, `label_conflict_group`, `dup_copies` (how many copies existed), `dup_locations`,
`near_dup_cluster`, `near_dup_mixed_labels`, `short_prompt_flag`.

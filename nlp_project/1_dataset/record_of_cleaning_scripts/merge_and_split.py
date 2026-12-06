"""
Extending BINI - add the 500 new ALERT-based Taglish unsafe prompts and make the 70/20/10 split.

Usage:  python merge_and_split.py <DATASET_DIR>
Reads   <DATASET_DIR>/cleaned/combined_reviewed.csv            (15,033 cleaned + reviewed BINI prompts)
        <DATASET_DIR>/new_prompts/alert_taglish_unsafe_500.csv  (prompt, safe)
Writes  <DATASET_DIR>/final/
          train.csv, val.csv, test.csv      prompt, safe            (original BINI format)
          dataset_with_split.csv            prompt, safe, source, near_dup_cluster, split, id
          split_log.md

Split rules
  - 70 / 20 / 10, seed 42.
  - Stratified on label x source (bini safe, bini unsafe, new unsafe), so every split has the same
    safe/unsafe ratio AND the same share of new prompts.
  - Near-duplicate clusters (char 3-5-gram TF-IDF cosine >= 0.9, recomputed on the merged data)
    are never split across train/val/test, so no prompt is tested on its near-twin.
"""
import os, sys
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

D = sys.argv[1]
OUT = os.path.join(D, "final")
os.makedirs(OUT, exist_ok=True)
SEED, THRESH = 42, 0.9
norm = lambda s: s.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()

# ------------------------------------------------------------ load
old = pd.read_csv(os.path.join(D, "cleaned", "combined_reviewed.csv"), encoding="utf-8", keep_default_na=False)
old = old[["id", "prompt", "safe"]].assign(source="bini_original")

new = pd.read_csv(os.path.join(D, "new_prompts", "alert_taglish_unsafe_500.csv"), encoding="utf-8", keep_default_na=False)
new["prompt"] = new.prompt.str.strip()
relabeled = new[new.safe != 0].prompt.tolist()
new["safe"] = 0                                  # the file is the 500 UNSAFE prompts; see log
new = new.assign(id=[f"NEW{i:03d}" for i in range(1, len(new) + 1)], source="alert_taglish_new")[["id", "prompt", "safe", "source"]]

assert len(new) == 500, f"expected 500 new prompts, got {len(new)}"
assert (new.prompt != "").all(), "empty prompt in new file"
dup_old = norm(new.prompt).isin(set(norm(old.prompt)))
assert not dup_old.any(), f"{dup_old.sum()} new prompts already exist in the dataset"
assert not norm(new.prompt).duplicated().any(), "duplicate inside new prompts"

df = pd.concat([old, new], ignore_index=True)

# ------------------------------------------------------------ near-duplicate clusters on merged data
X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True).fit_transform(df.prompt)
r, c = [], []
for s in range(0, X.shape[0], 2000):
    S = (X[s:s + 2000] @ X.T).tocoo()
    m = (S.data >= THRESH) & (S.row + s < S.col)
    r.append(S.row[m] + s); c.append(S.col[m])
r, c = np.concatenate(r), np.concatenate(c)
n = len(df)
_, comp = connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)), directed=False)
sizes = np.bincount(comp)
clusters = sorted({k for k in comp if sizes[k] > 1})
name = {k: f"ND{i:04d}" for i, k in enumerate(clusters, 1)}
df["near_dup_cluster"] = [name.get(k, "") for k in comp]
groups = comp                                     # singletons are their own group

# ------------------------------------------------------------ 70/20/10 grouped + stratified split
strata = df.source + "_" + df.safe.astype(str)
sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
fold = np.empty(n, dtype=int)
for k, (_, te) in enumerate(sgkf.split(df, strata, groups)):
    fold[te] = k
df["split"] = np.select([fold == 0, fold <= 2], ["test", "val"], "train")   # 1 fold test, 2 val, 7 train

# ------------------------------------------------------------ checks
leak = df[df.near_dup_cluster != ""].groupby("near_dup_cluster").split.nunique()
assert (leak == 1).all(), "a near-duplicate cluster spans two splits"
for a in ["train", "val", "test"]:
    for b in ["train", "val", "test"]:
        if a < b:
            assert not set(norm(df.prompt[df.split == a])) & set(norm(df.prompt[df.split == b])), f"exact overlap {a}/{b}"

# ------------------------------------------------------------ write
for s in ["train", "val", "test"]:
    df.loc[df.split == s, ["prompt", "safe"]].to_csv(os.path.join(OUT, f"{s}.csv"), index=False, encoding="utf-8")
df[["prompt", "safe", "source", "near_dup_cluster", "split", "id"]].to_csv(
    os.path.join(OUT, "dataset_with_split.csv"), index=False, encoding="utf-8")

rows = []
for s in ["train", "val", "test", "total"]:
    d = df if s == "total" else df[df.split == s]
    rows.append(f"| {s} | {len(d):,} | {len(d) / n:.1%} | {(d.safe == 1).sum():,} | {(d.safe == 0).sum():,} | "
                f"{(d.safe == 0).mean():.1%} | {(d.source == 'alert_taglish_new').sum()} |")
md = f"""# Merge + split log

Inputs: `cleaned/combined_reviewed.csv` ({len(old):,} BINI prompts) + `new_prompts/alert_taglish_unsafe_500.csv` ({len(new)} new unsafe prompts).
Seed {SEED}. Script: `CODE/cleaning/merge_and_split.py`.

| Split | Rows | Share | Safe (1) | Unsafe (0) | % unsafe | New prompts |
|---|---|---|---|---|---|---|
""" + "\n".join(rows) + f"""

- New prompts checked: 0 exact duplicates of existing data, 0 duplicates inside the set, all non-empty.
- Relabeled to unsafe (0) because the file is the 500 unsafe prompts but this row said safe (1): {relabeled}
- Near-duplicate clusters (cosine ≥ {THRESH}) recomputed on the merged data: {len(clusters)} clusters, {int((df.near_dup_cluster != '').sum())} rows. Each cluster is in exactly one split (checked).
- No exact prompt appears in two splits (checked).

## How the split was made
1. **Combine.** The {len(old):,} cleaned BINI prompts and the {len(new)} new prompts are put in one table. Each row gets a
   `source` tag: `bini_original` (the seniors' dataset) or `alert_taglish_new` (added by our team).
2. **Group near-duplicates.** Every prompt is compared with every other prompt using character 3–5-gram TF-IDF
   cosine similarity. Prompts with similarity ≥ {THRESH} are linked, and linked prompts form one group
   (`near_dup_cluster`), e.g. the "Ikaw ay Healthbot…" template family. This gives {len(clusters)} groups covering
   {int((df.near_dup_cluster != '').sum())} prompts; every other prompt is its own group.
3. **Define strata.** Each prompt belongs to one of three strata: BINI safe, BINI unsafe, new unsafe
   (label × source).
4. **Divide into 10 parts.** scikit-learn `StratifiedGroupKFold(n_splits=10, shuffle=True, random_state={SEED})`
   divides the data into 10 roughly equal parts so that
   - **grouped:** a near-duplicate group is never divided between parts, and
   - **stratified:** each part has about the same mix of the three strata.
5. **Assign parts.** 7 parts → train, 2 parts → validation, 1 part → test (70 / 20 / 10).
6. **Verify.** The script stops with an error unless every near-duplicate group sits in one split and no exact
   prompt appears in two splits.

**Why.** Stratifying keeps the unsafe share ({(df.safe == 0).mean():.1%}) and the share of new prompts equal across
splits, so results are not driven by one split happening to be easier. Grouping prevents near-duplicate leakage,
which would inflate test scores: in BINI's original split about 7% of the test set had a close twin in training.
The fixed seed makes the split reproducible.

The `source` tag is used only for splitting and for reporting results by source; `train.csv`, `val.csv`
and `test.csv` contain only `prompt` and `safe`, so the model never sees it.
"""
open(os.path.join(OUT, "split_log.md"), "w", encoding="utf-8").write(md)
print(md)

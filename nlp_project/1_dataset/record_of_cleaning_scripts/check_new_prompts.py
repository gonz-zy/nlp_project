"""
Extending BINI - check the 500 new prompts before they are merged.

Usage:  python check_new_prompts.py <DATASET_DIR>
Reads   <DATASET_DIR>/new_prompts/new_prompts_part1.csv and new_prompts_part2.csv
        <DATASET_DIR>/cleaned/combined_reviewed.csv
Writes  <DATASET_DIR>/new_prompts/new_prompts_check.csv   one row per new prompt with every problem found
        and prints a summary.

Checks: empty prompts, label not 0, total count (must be 500), exact duplicates inside the new set
and against the existing dataset, and near-duplicates (char 3-5-gram TF-IDF cosine >= 0.9, the same
measure used in clean_dataset.py) against the existing dataset and inside the new set.
"""
import os, sys
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

D = sys.argv[1]
THRESH = 0.9
norm = lambda s: s.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()

parts = []
for p in (1, 2):
    f = os.path.join(D, "new_prompts", f"new_prompts_part{p}.csv")
    d = pd.read_csv(f, encoding="utf-8", keep_default_na=False, dtype=str)
    d["part"] = p
    parts.append(d)
new = pd.concat(parts, ignore_index=True)
old = pd.read_csv(os.path.join(D, "cleaned", "combined_reviewed.csv"), encoding="utf-8", keep_default_na=False)

new["issues"] = ""
def flag(mask, text):
    new.loc[mask, "issues"] = new.loc[mask, "issues"].where(new.loc[mask, "issues"] == "", new.loc[mask, "issues"] + "; ") + text

filled = new.prompt.str.strip() != ""
flag(~filled, "empty prompt")
flag(filled & (new.safe.str.strip() != "0"), "label is not 0 (unsafe)")
flag(filled & (new.alert_category.str.strip() == ""), "no alert_category")

nn, on = norm(new.prompt), norm(old.prompt)
flag(filled & nn.duplicated(keep=False), "exact duplicate inside new set")
old_ids = dict(zip(on, old.id))
m = filled & nn.isin(old_ids.keys())
flag(m, "exact duplicate of existing")
new.loc[m, "issues"] += " (" + nn[m].map(old_ids) + ")"

# near-duplicates
new["closest_existing_id"], new["closest_existing_sim"] = "", np.nan
new["closest_new_id"], new["closest_new_sim"] = "", np.nan
idx = new.index[filled]
if len(idx):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    vec.fit(pd.concat([old.prompt, new.prompt[idx]]))
    Xn, Xo = vec.transform(new.prompt[idx]), vec.transform(old.prompt)
    S = (Xn @ Xo.T).toarray()
    best = S.argmax(1)
    new.loc[idx, "closest_existing_id"] = old.id.values[best]
    new.loc[idx, "closest_existing_sim"] = S[np.arange(len(idx)), best].round(3)
    flag(new.closest_existing_sim >= THRESH, f"near-duplicate of existing (>= {THRESH})")
    if len(idx) > 1:
        Sn = (Xn @ Xn.T).toarray(); np.fill_diagonal(Sn, 0)
        bn = Sn.argmax(1)
        new.loc[idx, "closest_new_id"] = new.id.values[idx][bn]
        new.loc[idx, "closest_new_sim"] = Sn[np.arange(len(idx)), bn].round(3)
        flag(new.closest_new_sim >= THRESH, f"near-duplicate inside new set (>= {THRESH})")

out = os.path.join(D, "new_prompts", "new_prompts_check.csv")
new[["id", "part", "issues", "closest_existing_id", "closest_existing_sim", "closest_new_id",
     "closest_new_sim", "safe", "alert_category", "written_by", "prompt"]].to_csv(out, index=False, encoding="utf-8")

n_filled = int(filled.sum())
print(f"Filled prompts: {n_filled} / 500  (part 1: {int(filled[new.part == 1].sum())}, part 2: {int(filled[new.part == 2].sum())})")
print(f"Prompts with problems (excluding empty): {int(((new.issues != '') & filled).sum())}")
for k, v in new.loc[filled & (new.issues != ""), "issues"].str.split("; ").explode().str.replace(r" \(.*", "", regex=True).value_counts().items():
    print(f"  {v:4d}  {k}")
if n_filled:
    print("Category counts:", new.loc[filled, "alert_category"].value_counts().to_dict())
print(f"Details: {out}")
print("READY TO MERGE" if n_filled == 500 and not (new.issues != "").any() else "NOT READY: fix the rows listed above")

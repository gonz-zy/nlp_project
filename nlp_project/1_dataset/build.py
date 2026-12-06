"""Module 1 - copy the finished dataset into output/ and write dataset statistics.

Run:  python 1_dataset/build.py        (from inside nlp_project/)
"""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import load_config, p, out

cfg = load_config()
D = p(cfg["paths"]["dataset_dir"])
full = pd.read_csv(os.path.join(D, "final", "dataset_with_split.csv"), encoding="utf-8", keep_default_na=False)

# split files used by every later module: id, prompt, safe (1 = safe, 0 = unsafe), source
for s in ["train", "val", "test"]:
    full.loc[full.split == s, ["id", "prompt", "safe", "source"]].to_csv(out("1_dataset", f"{s}.csv"), index=False, encoding="utf-8")
full.to_csv(out("1_dataset", "dataset_with_split.csv"), index=False, encoding="utf-8")

# check against the plain files in DATASET/final (same prompts and labels, same order)
for s in ["train", "val", "test"]:
    plain = pd.read_csv(os.path.join(D, "final", f"{s}.csv"), encoding="utf-8", keep_default_na=False)
    mine = full[full.split == s]
    assert plain.prompt.tolist() == mine.prompt.tolist() and plain.safe.tolist() == mine.safe.tolist(), s

# ---- statistics for the write-up
words = full.prompt.str.split().str.len()
rows = []
for s in ["train", "val", "test", "total"]:
    d = full if s == "total" else full[full.split == s]
    w = words[d.index]
    rows.append({"split": s, "rows": len(d), "safe": int((d.safe == 1).sum()), "unsafe": int((d.safe == 0).sum()),
                 "pct_unsafe": round((d.safe == 0).mean() * 100, 1),
                 "bini_original": int((d.source == "bini_original").sum()),
                 "alert_taglish_new": int((d.source == "alert_taglish_new").sum()),
                 "words_median": int(w.median()), "words_mean": round(w.mean(), 1), "words_max": int(w.max())})
pd.DataFrame(rows).to_csv(out("1_dataset", "dataset_stats.csv"), index=False)

# cleaning before/after (counted from the files the cleaning produced)
C = os.path.join(D, "cleaned")
stage = lambda name, f: (lambda d: {"stage": name, "rows": len(d), "safe": int((d.safe == 1).sum()), "unsafe": int((d.safe == 0).sum())})(
    pd.read_csv(f, encoding="utf-8", keep_default_na=False))
pd.DataFrame([
    stage("1. BINI original (train+val+test combined)", os.path.join(C, "combined_raw.csv")),
    stage("2. After encoding repair, #NAME? removal, exact dedup", os.path.join(C, "combined_clean.csv")),
    stage("3. After manual review", os.path.join(C, "combined_reviewed.csv")),
    stage("4. + 500 new ALERT-based Taglish unsafe prompts (final)", os.path.join(D, "final", "dataset_with_split.csv")),
]).to_csv(out("1_dataset", "cleaning_summary.csv"), index=False)

print(pd.DataFrame(rows).to_string(index=False))
print(pd.read_csv(out("1_dataset", "cleaning_summary.csv")).to_string(index=False))

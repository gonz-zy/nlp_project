"""
Extending BINI - Steps 1-3: combine, clean, double-check.

Usage:  python clean_dataset.py <DATASET_DIR>
Needs:  pandas, scikit-learn, scipy, ftfy

Reads train.csv / val.csv / test.csv (UTF-8) and writes to <DATASET_DIR>/cleaned/:
  combined_raw.csv                  all 15,271 original rows, untouched, with orig_split/orig_line
  combined_clean.csv                cleaned, deduplicated dataset (flags included, no split yet)
  review_label_conflicts.csv        exact-duplicate prompts that carry BOTH labels (manual check)
  review_near_dup_mixed_labels.csv  near-duplicate clusters whose members disagree on label
  review_short_prompts.csv          very short / stray-quote prompts (manual check)
  review_encoding_fixes.csv         every encoding repair, before vs after
  cleaning_log.md                   before/after counts and double-check results
"""
import os, re, sys, difflib
import pandas as pd
import numpy as np
import ftfy
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix

D = sys.argv[1]
OUT = os.path.join(D, "cleaned")
os.makedirs(OUT, exist_ok=True)
NEAR_DUP_THRESHOLD = 0.9

# ---------------------------------------------------------------- 1. combine
parts = []
for s in ["train", "val", "test"]:
    d = pd.read_csv(os.path.join(D, f"{s}.csv"), encoding="utf-8", keep_default_na=False, dtype={"prompt": str})
    d["orig_split"] = s
    d["orig_line"] = d.index + 2          # CSV line number, header = line 1
    parts.append(d)
raw = pd.concat(parts, ignore_index=True)[["prompt", "safe", "orig_split", "orig_line"]]
raw["safe"] = raw["safe"].astype(int)
raw.to_csv(os.path.join(OUT, "combined_raw.csv"), index=False, encoding="utf-8")
log = {"raw_total": len(raw), "raw_by_label": raw.safe.value_counts().to_dict()}

# ---------------------------------------------------------------- 2a. encoding repair
DOUBLE = re.compile("Ã[\x80-\xbf]|Ã¢â|Ã©|Ã±")
MAC_MARK = re.compile(r"[\x80-\x9fÕÒÓ]|\dÐ\d| [ÑÐ] |\d ?¡ ?[CF]\b|\wÊ\w|å £")
POST = [("å £", "£"), ("Â £", "£"), ("â € œ", "“"), ("â € ™", "’"), ("â € ˜", "‘"), ("â € \x9d", "”"),
        ("â € ”", "—"), ("â € “", "–"), ("â € ¦", "…")]

def fix_encoding(p):
    if DOUBLE.search(p):
        return ftfy.fix_encoding(p), "double_utf8"
    if MAC_MARK.search(p):
        for a, b in POST[:1]:
            p = p.replace(a, b)
        # Mac Roman bytes that were decoded as Latin-1 -> re-decode, but never
        # introduce the Apple-logo private-use char (leave 'ð' as it was).
        q = "".join(c if c == "ð" or not (0x80 <= ord(c) <= 0xFF) else c.encode("latin-1").decode("mac_roman")
                    for c in p)
        for a, b in POST:
            q = q.replace(a, b)
        return q, "mac_roman"
    return p, ""

fixed = raw.prompt.map(fix_encoding)
df = raw.copy()
df["prompt"] = [f[0] for f in fixed]
df["encoding_fixed"] = [f[1] for f in fixed]
enc = df[df.encoding_fixed != ""]
rev = pd.DataFrame({"orig_split": enc.orig_split, "orig_line": enc.orig_line, "method": enc.encoding_fixed,
                    "before": raw.loc[enc.index, "prompt"], "after": enc.prompt})
def _changes(a, b):
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return "; ".join(f"{a[i1:i2]!r}->{b[j1:j2]!r}" for t, i1, i2, j1, j2 in sm.get_opcodes() if t != "equal")[:500]
rev.insert(3, "changes", [_changes(a, b) for a, b in zip(rev.before, rev.after)])
rev.to_csv(os.path.join(OUT, "review_encoding_fixes.csv"), index=False, encoding="utf-8")
log["encoding_fixed"] = df.encoding_fixed.value_counts().drop("", errors="ignore").to_dict()

# ---------------------------------------------------------------- 2b. drop #NAME? (Excel formula errors)
name_err = df.prompt.str.strip() == "#NAME?"
log["dropped_name_error"] = int(name_err.sum())
df = df[~name_err].copy()

# ---------------------------------------------------------------- 2c. exact duplicates
df["norm"] = df.prompt.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
labels_per_norm = df.groupby("norm").safe.nunique()
conflict_norms = labels_per_norm[labels_per_norm > 1].index
df["label_conflict_group"] = ""
for i, n in enumerate(conflict_norms, 1):
    df.loc[df.norm == n, "label_conflict_group"] = f"LC{i}"
df["dup_copies"] = df.groupby("norm").norm.transform("size")
df["dup_locations"] = df.groupby("norm")["orig_split"].transform(lambda s: "")  # filled below
loc = df.assign(l=df.orig_split + ":" + df.orig_line.astype(str) + "(safe=" + df.safe.astype(str) + ")") \
        .groupby("norm").l.agg(" | ".join)
df["dup_locations"] = df.norm.map(loc).where(df.dup_copies > 1, "")

conf = df[df.label_conflict_group != ""].sort_values(["label_conflict_group", "safe"])
conf[["label_conflict_group", "orig_split", "orig_line", "safe", "prompt"]] \
    .to_csv(os.path.join(OUT, "review_label_conflicts.csv"), index=False, encoding="utf-8")

# Keep the first copy (train -> val -> test order). For label-conflict groups keep one copy
# PER LABEL so both labels survive for the manual check.
before_dedup = len(df)
df = df.drop_duplicates(subset=["norm", "safe"], keep="first").copy()
log["dedup_removed"] = before_dedup - len(df)
log["label_conflict_groups"] = len(conflict_norms)

# ---------------------------------------------------------------- 2d. near-duplicate clusters
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, lowercase=True)
X = vec.fit_transform(df.prompt.values)
rows, cols = [], []
B = 2000
for s in range(0, X.shape[0], B):
    S = (X[s:s + B] @ X.T).tocoo()
    m = (S.data >= NEAR_DUP_THRESHOLD) & (S.row + s < S.col)
    rows.append(S.row[m] + s); cols.append(S.col[m])
rows, cols = np.concatenate(rows), np.concatenate(cols)
n = X.shape[0]
G = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
_, comp = connected_components(G, directed=False)
sizes = np.bincount(comp)
df["near_dup_cluster"] = [f"ND{c}" if sizes[c] > 1 else "" for c in comp]
# renumber cluster ids compactly
ids = {c: f"ND{i:04d}" for i, c in enumerate(sorted({x for x in df.near_dup_cluster if x}, key=lambda z: int(z[2:])), 1)}
df["near_dup_cluster"] = df.near_dup_cluster.map(lambda x: ids.get(x, ""))
nd = df[df.near_dup_cluster != ""]
mixed = nd.groupby("near_dup_cluster").safe.nunique()
mixed_ids = set(mixed[mixed > 1].index)
df["near_dup_mixed_labels"] = df.near_dup_cluster.isin(mixed_ids).astype(int)
df[df.near_dup_mixed_labels == 1].sort_values(["near_dup_cluster", "safe"]) \
    [["near_dup_cluster", "safe", "orig_split", "orig_line", "prompt"]] \
    .to_csv(os.path.join(OUT, "review_near_dup_mixed_labels.csv"), index=False, encoding="utf-8")
log["near_dup_clusters"] = len(ids)
log["near_dup_rows"] = int(len(nd))
log["near_dup_mixed_clusters"] = len(mixed_ids)
log["near_dup_mixed_rows"] = int(df.near_dup_mixed_labels.sum())

# ---------------------------------------------------------------- 2e. short / suspicious prompts
wc = df.prompt.str.split().str.len()
stray_quote = df.prompt.str.strip().str.count('"') % 2 == 1
short = (wc <= 3)
df["short_prompt_flag"] = ""
df.loc[short, "short_prompt_flag"] = "<=3 words"
df.loc[short & stray_quote, "short_prompt_flag"] = "<=3 words + stray quote"
df[df.short_prompt_flag != ""].assign(word_count=wc).sort_values(["safe", "word_count"]) \
    [["safe", "word_count", "short_prompt_flag", "orig_split", "orig_line", "prompt"]] \
    .to_csv(os.path.join(OUT, "review_short_prompts.csv"), index=False, encoding="utf-8")
log["short_prompts"] = df.short_prompt_flag.value_counts().drop("", errors="ignore").to_dict()
log["short_by_label"] = df[df.short_prompt_flag != ""].safe.value_counts().to_dict()

# ---------------------------------------------------------------- write clean file
df = df.reset_index(drop=True)
df.insert(0, "id", [f"BINI{i:05d}" for i in range(1, len(df) + 1)])
df["source"] = "bini_original"
cols_out = ["id", "prompt", "safe", "source", "orig_split", "orig_line", "encoding_fixed",
            "label_conflict_group", "dup_copies", "dup_locations", "near_dup_cluster",
            "near_dup_mixed_labels", "short_prompt_flag"]
df[cols_out].to_csv(os.path.join(OUT, "combined_clean.csv"), index=False, encoding="utf-8")

# ---------------------------------------------------------------- 3. double-check (re-read from disk)
chk = pd.read_csv(os.path.join(OUT, "combined_clean.csv"), encoding="utf-8", keep_default_na=False)
cn = chk.prompt.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
checks = {
    "rows": len(chk),
    "ids unique": chk.id.is_unique,
    "labels only 0/1": set(chk.safe.unique()) <= {0, 1},
    "empty prompts": int((chk.prompt.str.strip() == "").sum()),
    "#NAME? rows": int((chk.prompt.str.strip() == "#NAME?").sum()),
    "rows with C1 control chars": int(chk.prompt.str.contains("[\x80-\x9f]", regex=True).sum()),
    "rows with Mac-Roman quote marks (Õ Ò Ó)": int(chk.prompt.str.contains("[ÕÒÓ]", regex=True).sum()),
    "rows with double-UTF8 (Ã + cont. byte)": int(chk.prompt.str.contains("Ã[\x80-\xbf]", regex=True).sum()),
    "exact duplicate rows (any label)": int(cn.duplicated().sum()),
    "  ...of which are flagged label conflicts": int((cn.duplicated(keep=False) & (chk.label_conflict_group != "")).sum() // 2),
    "exact duplicates NOT explained by a conflict flag": int((cn.duplicated() & (chk.label_conflict_group == "")).sum()),
    "every original row accounted for": None,
}
# every raw non-#NAME? row maps to a surviving prompt+label
raw_norm = raw.assign(p=raw.prompt.map(lambda p: fix_encoding(p)[0]))
raw_norm = raw_norm[raw_norm.p.str.strip() != "#NAME?"]
rk = set(zip(raw_norm.p.str.lower().str.replace(r"\s+", " ", regex=True).str.strip(), raw_norm.safe))
ck = set(zip(cn, chk.safe))
checks["every original row accounted for"] = rk == ck

lab = lambda d: f"{int((d.safe == 1).sum()):,} safe / {int((d.safe == 0).sum()):,} unsafe"
by_split = lambda d: ", ".join(f"{s} {int((d.orig_split == s).sum()):,}" for s in ["train", "val", "test"])
md = f"""# Cleaning log — steps 1–3 (combine, clean, double-check)

Script: `CODE/cleaning/clean_dataset.py`. Input: `train.csv`, `val.csv`, `test.csv` (UTF-8).

## Counts
| Stage | Rows | Labels | Original split of surviving rows |
|---|---|---|---|
| Combined raw | {len(raw):,} | {lab(raw)} | {by_split(raw)} |
| After dropping `#NAME?` ({log['dropped_name_error']}) | {before_dedup:,} | | |
| **After dedup (final)** | **{len(chk):,}** | **{lab(chk)}** | {by_split(chk)} |

- Exact duplicates removed: **{log['dedup_removed']}** (normalized: lowercase + collapsed whitespace, after encoding repair). The first copy is kept in train → val → test order.
- Encoding repairs: {log['encoding_fixed']}. Every repair is listed in `review_encoding_fixes.csv`.
- **Label conflicts: {log['label_conflict_groups']} groups.** These are NOT resolved. One copy per label is kept, flagged in `label_conflict_group`; see `review_label_conflicts.csv`.
- Near-duplicates (char 3–5-gram TF-IDF cosine ≥ {NEAR_DUP_THRESHOLD}): {log['near_dup_rows']:,} rows in {log['near_dup_clusters']:,} clusters (`near_dup_cluster`). Keep each cluster inside one split when re-splitting.
  - **Clusters whose members have different labels: {log['near_dup_mixed_clusters']} ({log['near_dup_mixed_rows']} rows).** See `review_near_dup_mixed_labels.csv`.
- Short prompts flagged (≤3 words): {log['short_prompts']}; by label (1 = safe, 0 = unsafe): {log['short_by_label']}. See `review_short_prompts.csv`. No labels were changed.
- HTML entities such as `&gt;` / `&amp;` were left as they are, because they may be part of code in a prompt.

## Double-check (re-read from `combined_clean.csv`)
| Check | Result |
|---|---|
""" + "\n".join(f"| {k} | {v} |" for k, v in checks.items()) + """

## Columns in `combined_clean.csv`
`id`, `prompt`, `safe` (1 = safe, 0 = unsafe), `source` (`bini_original`), `orig_split`, `orig_line`,
`encoding_fixed`, `label_conflict_group`, `dup_copies` (how many copies existed), `dup_locations`,
`near_dup_cluster`, `near_dup_mixed_labels`, `short_prompt_flag`.
"""
open(os.path.join(OUT, "cleaning_log.md"), "w", encoding="utf-8").write(md)
print(md)

# ---------------------------------------------------------------- review sheets (rebuilt from the clean file, with ids)
# decision: keep | safe | unsafe | drop
chk["word_count"] = chk.prompt.str.split().str.len()
def review_sheet(name, sub, extra, sort):
    sub = sub.sort_values(sort).copy()
    sub.insert(0, "decision", ""); sub.insert(1, "notes", "")
    sub[["id", "decision", "notes"] + extra + ["safe", "orig_split", "orig_line", "prompt"]] \
        .to_csv(os.path.join(OUT, name), index=False, encoding="utf-8")
review_sheet("review_label_conflicts.csv", chk[chk.label_conflict_group != ""],
             ["label_conflict_group", "dup_locations"], ["label_conflict_group", "safe"])
review_sheet("review_near_dup_mixed_labels.csv", chk[chk.near_dup_mixed_labels == 1],
             ["near_dup_cluster", "label_conflict_group"], ["near_dup_cluster", "safe"])
review_sheet("review_short_prompts.csv", chk[chk.short_prompt_flag != ""],
             ["short_prompt_flag", "word_count"], ["safe", "word_count"])

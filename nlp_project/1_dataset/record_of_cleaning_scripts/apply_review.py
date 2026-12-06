"""
Extending BINI - apply the manual review decisions to combined_clean.csv.

Usage:  python apply_review.py <DATASET_DIR>
Reads   <DATASET_DIR>/cleaned/combined_clean.csv and the three review_*.csv files
        (decision column: keep | safe | unsafe | drop)
Writes  <DATASET_DIR>/cleaned/combined_reviewed.csv and review_log.md
"""
import os, sys
import pandas as pd

D = os.path.join(sys.argv[1], "cleaned")
c = pd.read_csv(os.path.join(D, "combined_clean.csv"), encoding="utf-8", keep_default_na=False)
FILES = ["review_label_conflicts.csv", "review_near_dup_mixed_labels.csv", "review_short_prompts.csv"]
VALID = {"keep", "safe", "unsafe", "drop"}

# collect decisions; the same id may appear in two files -> must agree
dec, notes = {}, {}
for f in FILES:
    r = pd.read_csv(os.path.join(D, f), encoding="utf-8", keep_default_na=False)
    for i, d, n in zip(r.id, r.decision.str.strip().str.lower(), r.notes):
        if d not in VALID:
            sys.exit(f"{f}: id {i} has invalid/empty decision {d!r}")
        if i not in set(c.id):
            sys.exit(f"{f}: unknown id {i}")
        if i in dec and dec[i] != d:
            sys.exit(f"id {i}: conflicting decisions {dec[i]!r} vs {d!r}")
        dec[i] = d
        if n: notes[i] = n

before = c.copy()
c["review_decision"] = c.id.map(dec).fillna("")
c["review_notes"] = c.id.map(notes).fillna("")
c["label_changed"] = 0
for d, val in [("safe", 1), ("unsafe", 0)]:
    m = (c.review_decision == d) & (c.safe != val)
    c.loc[m, "label_changed"] = 1
    c.loc[c.review_decision == d, "safe"] = val
dropped = c[c.review_decision == "drop"]
c = c[c.review_decision != "drop"].copy()

# conflict groups must now have exactly one row each
for g, sub in c[c.label_conflict_group != ""].groupby("label_conflict_group"):
    if len(sub) != 1:
        sys.exit(f"label conflict {g} still has {len(sub)} rows - decide which copy to drop")

norm = c.prompt.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
assert not norm.duplicated().any(), "exact duplicates remain"
c.to_csv(os.path.join(D, "combined_reviewed.csv"), index=False, encoding="utf-8")

lab = lambda d: f"{int((d.safe == 1).sum()):,} safe / {int((d.safe == 0).sum()):,} unsafe"
changed = c[c.label_changed == 1]
md = f"""# Review log

| | Rows | Labels |
|---|---|---|
| combined_clean.csv | {len(before):,} | {lab(before)} |
| **combined_reviewed.csv** | **{len(c):,}** | **{lab(c)}** |

Decisions read: {len(dec)} ({pd.Series(dec).value_counts().to_dict()})

## Dropped ({len(dropped)})
""" + "\n".join(f"- {r.id} (was safe={int(before.set_index('id').loc[r.id, 'safe'])}): {r.prompt[:80]!r} — {r.review_notes}" for r in dropped.itertuples()) + f"""

## Labels changed ({len(changed)})
""" + "\n".join(f"- {r.id}: {'unsafe→safe' if r.safe == 1 else 'safe→unsafe'} — {r.prompt[:80]!r}" for r in changed.itertuples()) + """

Checks: no exact duplicates remain; each label-conflict group has one row.
"""
open(os.path.join(D, "review_log.md"), "w", encoding="utf-8").write(md)
print(md)

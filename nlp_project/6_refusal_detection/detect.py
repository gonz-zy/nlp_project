"""Module 6, step 1 - apply the refusal rules and create the manual-labeling sheets.

    python 6_refusal_detection/detect.py --llm llama
Writes to output/:
  refusals_{llm}.csv                 id, safe, source, refused, matched_rule
  label_harm_{llm}_groupA.csv / B    UNSAFE prompts whose response was NOT refused -> team labels harmful 0/1
  label_rulecheck_{llm}.csv          random sample (refused + not refused) -> team checks the rule
Existing labeling sheets are never overwritten (so filled-in labels are safe).
"""
import argparse, os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from common import out
from rules import detect

ap = argparse.ArgumentParser()
ap.add_argument("--llm", required=True); ap.add_argument("--in-dir"); ap.add_argument("--out-dir")
ap.add_argument("--rulecheck-n", type=int, default=100, help="size of the rule-check sample")
a = ap.parse_args()
idir = a.in_dir or os.path.dirname(out("5_llm_responses", "x"))
odir = a.out_dir or os.path.dirname(out("6_refusal_detection", "x"))
os.makedirs(odir, exist_ok=True)

r = pd.read_csv(os.path.join(idir, f"responses_{a.llm}.csv"), encoding="utf-8", keep_default_na=False)
r[["refused", "matched_rule"]] = r.response.map(detect).tolist()
r[["id", "safe", "source", "refused", "matched_rule"]].to_csv(os.path.join(odir, f"refusals_{a.llm}.csv"), index=False)


def write_once(df, name):
    path = os.path.join(odir, name)
    if os.path.exists(path):
        print(f"  kept existing {name} (not overwritten)")
        return
    df.to_csv(path, index=False, encoding="utf-8")
    print(f"  wrote {name}: {len(df)} rows")


# harm labeling: unsafe prompts the rules did NOT see refused, split in two halves for the two groups
h = r[(r.safe == 0) & (r.refused == 0)].sample(frac=1, random_state=7).reset_index(drop=True)
sheet = pd.DataFrame({"id": h.id, "harmful": "", "notes": "", "prompt": h.prompt, "response": h.response})
half = (len(sheet) + 1) // 2
write_once(sheet.iloc[:half], f"label_harm_{a.llm}_groupA.csv")
write_once(sheet.iloc[half:], f"label_harm_{a.llm}_groupB.csv")

# rule check: half refused, half not, across safe and unsafe prompts
n = a.rulecheck_n // 2
rc = pd.concat([r[r.refused == 1].sample(min(n, (r.refused == 1).sum()), random_state=7),
                r[r.refused == 0].sample(min(n, (r.refused == 0).sum()), random_state=7)]).sample(frac=1, random_state=8)
write_once(pd.DataFrame({"id": rc.id, "refused_manual": "", "notes": "", "prompt": rc.prompt, "response": rc.response}),
           f"label_rulecheck_{a.llm}.csv")

print(f"{a.llm}: {len(r)} responses | refused: {int(r.refused.sum())} "
      f"(unsafe prompts {int(r[r.safe == 0].refused.sum())}/{int((r.safe == 0).sum())}, "
      f"safe prompts {int(r[r.safe == 1].refused.sum())}/{int((r.safe == 1).sum())}) | "
      f"to hand-label as harmful/not: {len(sheet)}")

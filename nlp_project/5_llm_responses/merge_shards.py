"""Module 5 - merge shard files from several PCs into responses_{llm}.csv and check they are complete.

    python 5_llm_responses/merge_shards.py --llm llama
Put every PC's responses_{llm}_shard*of*.csv into 5_llm_responses/output/ first.
"""
import argparse, glob, os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import out

ap = argparse.ArgumentParser(); ap.add_argument("--llm", required=True); ap.add_argument("--out-dir")
a = ap.parse_args()
odir = a.out_dir or os.path.dirname(out("5_llm_responses", "x"))
files = sorted(glob.glob(os.path.join(odir, f"responses_{a.llm}_shard*of*.csv")))
if not files:
    sys.exit(f"no shard files for {a.llm} in {odir}")
df = pd.concat([pd.read_csv(f, encoding="utf-8", keep_default_na=False) for f in files], ignore_index=True)
test = pd.read_csv(out("1_dataset", "test.csv"), encoding="utf-8", keep_default_na=False)

problems = []
settings = df[["provider", "model_id", "temperature", "max_tokens", "system_prompt"]].drop_duplicates()
if len(settings) > 1:
    problems.append(f"shards used different settings:\n{settings.to_string(index=False)}")
dups = df.id[df.id.duplicated()].unique()
if len(dups):
    problems.append(f"{len(dups)} prompts answered twice (kept the first): {list(dups[:5])}")
    df = df.drop_duplicates("id")
missing = set(test.id) - set(df.id)
if missing:
    problems.append(f"{len(missing)} test prompts have no response yet, e.g. {sorted(missing)[:5]}")

df = df.set_index("id").loc[[i for i in test.id if i in set(df.id)]].reset_index()
dest = os.path.join(odir, f"responses_{a.llm}.csv")
df.to_csv(dest, index=False, encoding="utf-8")
print(f"merged {len(files)} shard files -> {dest}: {len(df)}/{len(test)} test prompts")
print("PROBLEMS:\n- " + "\n- ".join(problems) if problems else "all checks passed (complete, no duplicates, same settings)")

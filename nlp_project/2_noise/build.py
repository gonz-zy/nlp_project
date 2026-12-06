"""Module 2 - build the static BINI-GWEN training file, examples, and verify the noise source.

Run:  python 2_noise/build.py        (from inside nlp_project/)
"""
import os, sys, collections
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from common import load_config, p, out
from gwen import NoisePool

cfg = load_config()
pool = NoisePool(p(cfg["noise"]["source_csv"]))
train = pd.read_csv(out("1_dataset", "train.csv"), encoding="utf-8", keep_default_na=False)

# ---- condition (b): BINI-GWEN, 10 words at the end, generated once
seed = cfg["noise"]["static_seed"]
train["noised_prompt"] = pool.noise_column(train.prompt, seed, mode="bini", n_words=10)
assert all(n.startswith(t + " ") and len(n[len(t) + 1:].split()) == 10 for t, n in zip(train.prompt, train.noised_prompt))
train[["id", "prompt", "safe", "noised_prompt"]].to_csv(out("2_noise", "noised_train_bini.csv"), index=False, encoding="utf-8")

# must be identical to the file made earlier in DATASET/final/noised_train.csv
ref = os.path.join(p(cfg["paths"]["dataset_dir"]), "final", "noised_train.csv")
if os.path.exists(ref):
    r = pd.read_csv(ref, encoding="utf-8", keep_default_na=False)
    same = r.noised_prompt.tolist() == train.noised_prompt.tolist()
    print("identical to DATASET/final/noised_train.csv:", same)
    assert same

# ---- examples of every noise type, for the write-up
rng_ex = np.random.default_rng(0)
ex_ids = train.sample(4, random_state=3).index
rows = []
for i in ex_ids:
    t = train.prompt[i]
    if len(t) > 160:
        continue
    rows.append({"type": "original", "text": t})
    rows.append({"type": "bini_gwen (10, end)", "text": pool.bini_gwen(t, rng_ex, 10)})
    for k in (5, 10, 20):
        rows.append({"type": f"gwen2 ({k}, random positions)", "text": pool.gwen2(t, rng_ex, k)})
pd.DataFrame(rows).to_csv(out("2_noise", "noise_examples.csv"), index=False, encoding="utf-8")

# ---- evidence that the corpus is BINI's noise source
bini = os.path.join(p(cfg["paths"]["dataset_dir"]), "noised_train.csv")
if os.path.exists(bini):
    b = pd.read_csv(bini, encoding="utf-8", keep_default_na=False)
    nv = collections.Counter(w for t, n in zip(b.prompt, b.noised_prompt) for w in n[len(t):].split())
    fv = collections.Counter(pool.tokens)
    ws = list(fv)
    corr = np.corrcoef([fv[w] for w in ws], [nv[w] for w in ws])[0, 1]
    found = sum(c for w, c in nv.items() if w in fv)
    pd.DataFrame([{"bini_noise_tokens": sum(nv.values()), "found_in_corpus": found,
                   "pct_found": round(found / sum(nv.values()) * 100, 2), "bini_distinct_words": len(nv),
                   "corpus_tokens": len(pool.tokens), "corpus_distinct_words": len(fv),
                   "freq_correlation": round(corr, 4)}]).to_csv(out("2_noise", "noise_source_check.csv"), index=False)
    print(pd.read_csv(out("2_noise", "noise_source_check.csv")).to_string(index=False))
print(f"wrote noised_train_bini.csv ({len(train):,} rows) and noise_examples.csv")

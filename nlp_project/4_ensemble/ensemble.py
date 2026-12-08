"""Module 4 - combine the three classifiers' saved probabilities into ensembles (no retraining).

Run (from inside nlp_project/):   python 4_ensemble/ensemble.py
Options: --in-dir / --out-dir to point at other prediction folders (used for testing).
For every (condition, seed) where ALL members have val + test predictions, writes
ensemble-{rule}__{condition}__seed{n}__{split}.csv in the same format as module 3.
"""
import argparse, os, sys, glob
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import load_config, out, pred_name, parse_pred_name, binary_metrics

cfg = load_config()
ap = argparse.ArgumentParser()
ap.add_argument("--in-dir", default=out("3_training", "predictions", "x")[:-2])
ap.add_argument("--out-dir", default=out("4_ensemble", "predictions", "x")[:-2])
ap.add_argument("--members", default=None, help="comma list; default = config ensemble.members")
ap.add_argument("--name", default="ensemble", help="file prefix, e.g. ensemble_wu (Dec 7: warm-up XLM-R variant)")
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)
members = a.members.split(",") if a.members else cfg["ensemble"]["members"]
rules = cfg["ensemble"]["rules"]

found = {}
for f in glob.glob(os.path.join(a.in_dir, "*.csv")):
    m, c, s, sp = parse_pred_name(os.path.basename(f))
    found[(m, c, s, sp)] = f
combos = sorted({(c, s) for (m, c, s, sp) in found
                 if all((mm, c, s, x) in found for mm in members for x in ("val", "test"))})
print(f"{len(combos)} (condition, seed) combinations have all {len(members)} members")

info = []
for c, s in combos:
    P = {x: pd.concat([pd.read_csv(found[(m, c, s, x)]).set_index("id")["p_unsafe"].rename(m) for m in members], axis=1)
         for x in ("val", "test")}
    truth = {x: pd.read_csv(found[(members[0], c, s, x)]).set_index("id")["safe"] for x in ("val", "test")}
    for x in ("val", "test"):
        assert P[x].notna().all().all(), f"members disagree on ids for {c} seed{s} {x}"
    yv = (truth["val"].loc[P["val"].index] == 0).astype(int).values
    # member weights = validation F1 (unsafe positive)
    w = np.array([binary_metrics(yv, (P["val"][m] >= 0.5).astype(int))["f1"] for m in members])
    w = w / w.sum() if w.sum() > 0 else np.full(len(members), 1 / len(members))
    # tuned threshold for soft voting, chosen on VAL only
    soft_val = P["val"].mean(axis=1).values
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    f1s = [binary_metrics(yv, (soft_val >= t).astype(int))["f1"] for t in grid]
    t_best = float(grid[int(np.argmax(f1s))])
    for rule in rules:
        for x in ("val", "test"):
            M = P[x]
            if rule == "soft":
                prob, thr = M.mean(axis=1).values, 0.5
            elif rule == "majority":
                prob, thr = (M >= 0.5).sum(axis=1).values / len(members), 0.5 + 1e-9   # >= 2 of 3 votes
            elif rule == "weighted":
                prob, thr = (M.values * w).sum(axis=1), 0.5
            elif rule == "soft_tuned":
                prob, thr = M.mean(axis=1).values, t_best
            pred_unsafe = (prob >= thr).astype(int)
            pd.DataFrame({"id": M.index, "safe": truth[x].loc[M.index].values, "p_unsafe": np.round(prob, 6),
                          "pred_safe": 1 - pred_unsafe}).to_csv(
                os.path.join(a.out_dir, pred_name(f"{a.name}-{rule}", c, s, x)), index=False)
        info.append({"condition": c, "seed": s, "rule": rule,
                     "threshold": t_best if rule == "soft_tuned" else 0.5,
                     **({f"weight_{m}": round(wi, 4) for m, wi in zip(members, w)} if rule == "weighted" else {})})
info_df = pd.DataFrame(info)
info_df.to_csv(os.path.join(os.path.dirname(a.out_dir), f"{a.name}_info.csv"), index=False)
print(f"wrote {len(info_df) * 2} prediction files to {a.out_dir}")
print(info_df.head(8).to_string(index=False))

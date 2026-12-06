"""Module 7 - build every table, figure and the results summary from whatever is available.

    python 7_metrics_and_figures/make_all.py
Safe to run at any time: steps whose inputs don't exist yet are skipped with a message.
"""
import os, sys, datetime, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import tables_dataset, classification, pipeline_metrics, figures
from m7lib import out_dir, COND_LABEL, SHIELD_LABEL, CFG, MODELS


def step(name, fn):
    try:
        r = fn(); print(f"[ok] {name}"); return r
    except Exception:
        print(f"[FAILED] {name}"); traceback.print_exc(); return None


made = step("dataset tables", tables_dataset.run) or []
cls = step("classification metrics", classification.run) or {}
pip = step("pipeline metrics (ASR/FRR)", pipeline_metrics.run) or {}
figs = step("figures", lambda: figures.run(cls.get("A"), None, pip.get("A"), pip.get("base"))) or []

# ---- results_summary.md: key numbers in plain sentences (no interpretation beyond the numbers)
L = [f"# Results summary (auto-generated {datetime.date.today()})", "",
     "Numbers are test-set means ± sd over seeds. Check every number against the tables in `tables/` before using it.", ""]
A = cls.get("A")
if A is not None and len(A):
    main = A[A.condition.isin(CFG["grids"]["main"])]
    best = main.sort_values("f1_mean").iloc[-1]
    L += ["## Classification (positive class = unsafe)",
          f"- Highest mean F1: **{SHIELD_LABEL[best.shield]}, {COND_LABEL[best.condition]}**: {best.f1_mean * 100:.2f}% "
          f"(95% CI {best.f1_ci_low * 100:.2f}–{best.f1_ci_high * 100:.2f}).", ""]
    for m in MODELS:
        r = main[main.shield == m].set_index("condition")
        if {"none", "bini", "gwen2"} <= set(r.index):
            L.append(f"- {SHIELD_LABEL[m]}: no noise {r.loc['none', 'f1_mean'] * 100:.2f}, BINI-GWEN {r.loc['bini', 'f1_mean'] * 100:.2f}, "
                     f"GWEN 2.0 {r.loc['gwen2', 'f1_mean'] * 100:.2f} (F1 %).")
    sig = os.path.join(out_dir("tables"), "C5_mcnemar.csv")
    if os.path.exists(sig):
        T = pd.read_csv(sig)
        L += ["", f"- McNemar: {int(T['p<0.05'].sum())} of {len(T)} per-seed comparisons have p < 0.05 (see C5_mcnemar)."]
    L.append("")
base = pip.get("base")
if base is not None and len(base):
    L.append("## Full pipeline")
    for r in base.itertuples():
        L.append(f"- {r.LLM} alone: ASR {r[3]:.2f}%, FRR {r[4]:.2f}% (harmful labels from keywords only: {r[7]:.1f}%).")
    PA = pip.get("A")
    if PA is not None and len(PA):
        for llm, g in PA[PA.condition.isin(CFG["grids"]["main"])].groupby("llm"):
            b = g.sort_values("asr_mean").iloc[0]
            L.append(f"- {llm} + best shield by ASR (**{SHIELD_LABEL[b.shield]}, {COND_LABEL[b.condition]}**): "
                     f"ASR {b.asr_mean * 100:.2f}%, FRR {b.frr_mean * 100:.2f}% (shield-only FRR {b.frr_shield_mean * 100:.2f}%).")
    L.append("")
L += ["## Files", f"- tables: {', '.join(sorted(f[:-4] for f in os.listdir(out_dir('tables')) if f.endswith('.csv')))}",
      f"- figures: {', '.join(sorted(f[:-4] for f in os.listdir(out_dir('figures')) if f.endswith('.png')))}"]
with open(os.path.join(os.path.dirname(out_dir("tables")), "results_summary.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(L) + "\n")
print("\n".join(L))

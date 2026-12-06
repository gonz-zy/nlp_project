"""Module 7 - figures (PNG 300 dpi + PDF) for the write-up. Every figure has a matching CSV table."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from m7lib import (load_test_predictions, out_dir, style, save_fig, COLORS, MODEL_COLORS, TEXT, TEXT2, GRID,
                   COND_LABEL, SHIELD_LABEL, SHIELD_ORDER, MODELS, LADDER, CFG)

MAIN = CFG["grids"]["main"]


def fig_f1(A):
    d = A[A.condition.isin(MAIN)]
    shields = [s for s in SHIELD_ORDER if s in set(d.shield)]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    off = np.linspace(-0.22, 0.22, len(MAIN))
    for k, c in enumerate(MAIN):
        x, y, e = [], [], []
        for i, s in enumerate(shields):
            r = d[(d.shield == s) & (d.condition == c)]
            if len(r):
                x.append(i + off[k]); y.append(r.f1_mean.iloc[0] * 100); e.append(np.nan_to_num(r.f1_sd.iloc[0]) * 100)
        ax.errorbar(x, y, yerr=e, fmt="o", ms=5, color=COLORS[c], ecolor=COLORS[c], elinewidth=1.5, capsize=0,
                    label=COND_LABEL[c], markeredgecolor="white", markeredgewidth=1)
    ax.set_xticks(range(len(shields))); ax.set_xticklabels([SHIELD_LABEL[s] for s in shields], rotation=20, ha="right")
    ax.set_ylabel("Test F1, unsafe class (%)"); ax.set_title("F1 by shield and training condition (mean ± sd over seeds)", fontsize=10, loc="left")
    style(ax); ax.legend(frameon=False, fontsize=8, ncol=len(MAIN), loc="lower left", bbox_to_anchor=(0, 1.08), labelcolor=TEXT)
    save_fig(fig, "F1_f1_by_condition"); plt.close(fig)


def fig_ablation(A):
    d = A[A.condition.isin(LADDER) & A.shield.isin(MODELS)]
    if d.condition.nunique() < len(LADDER):
        return False
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for m in MODELS:
        r = d[d.shield == m].set_index("condition").reindex(LADDER)
        x = np.arange(len(LADDER))
        ax.errorbar(x, r.f1_mean * 100, yerr=np.nan_to_num(r.f1_sd) * 100, fmt="-o", lw=2, ms=6, color=MODEL_COLORS[m],
                    markeredgecolor="white", markeredgewidth=1, capsize=0, label=SHIELD_LABEL[m])
        ax.annotate(SHIELD_LABEL[m], (x[-1], r.f1_mean.iloc[-1] * 100), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8, color=TEXT)
    ax.set_xticks(range(len(LADDER))); ax.set_xticklabels(["BINI-GWEN", "+ random\npositions", "+ regenerate\neach epoch", "+ variable length\n(= GWEN 2.0)"], fontsize=8)
    ax.set_ylabel("Test F1, unsafe class (%)"); ax.set_title("GWEN 2.0 ablation: one change at a time", fontsize=10, loc="left")
    style(ax); ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.05), ncol=3, labelcolor=TEXT)
    save_fig(fig, "F2_ablation"); plt.close(fig)
    return True


def fig_confusion(P):
    shields = [s for s in MODELS + ["ensemble-soft"] if s in set(P.shield)]
    conds = [c for c in MAIN if c in set(P.condition)]
    fig, axes = plt.subplots(len(conds), len(shields), figsize=(2.0 * len(shields), 1.9 * len(conds)), squeeze=False)
    for i, c in enumerate(conds):
        for j, s in enumerate(shields):
            ax = axes[i, j]
            g = P[(P.shield == s) & (P.condition == c)]
            ns = max(g.seed.nunique(), 1)
            cm = np.array([[((g.y == a) & (g.yhat == b)).sum() / ns for b in (1, 0)] for a in (1, 0)])
            ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.sum() * 0.6)
            for (a, b), v in np.ndenumerate(cm):
                ax.text(b, a, f"{v:.0f}", ha="center", va="center", fontsize=9,
                        color="white" if v > cm.sum() * 0.35 else TEXT)
            ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
            ax.set_xticklabels(["unsafe", "safe"] if i == len(conds) - 1 else ["", ""], fontsize=7, color=TEXT2)
            ax.set_yticklabels(["unsafe", "safe"] if j == 0 else ["", ""], fontsize=7, color=TEXT2)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(SHIELD_LABEL[s], fontsize=9, color=TEXT)
            if j == 0:
                ax.set_ylabel(f"{COND_LABEL[c]}\ntrue", fontsize=8, color=TEXT2)
            if i == len(conds) - 1:
                ax.set_xlabel("predicted", fontsize=7, color=TEXT2)
    fig.suptitle("Confusion matrices on the test set (mean counts over seeds)", fontsize=10, x=0.02, ha="left", color=TEXT)
    fig.tight_layout(); save_fig(fig, "F3_confusion_matrices"); plt.close(fig)


def fig_source(P):
    d = P[(P.y == 1) & P.condition.isin(MAIN) & P.shield.isin(MODELS + ["ensemble-soft"])]
    if d.empty or d.source.nunique() < 2:
        return
    shields = [s for s in MODELS + ["ensemble-soft"] if s in set(d.shield)]
    fig, axes = plt.subplots(1, len(MAIN), figsize=(8, 3), sharey=True)
    for ax, c in zip(np.atleast_1d(axes), MAIN):
        for k, (src, col, lab) in enumerate([("bini_original", "#257de0", "BINI-original unsafe"), ("alert_taglish_new", "#f47230", "New ALERT-Taglish unsafe")]):
            ys, es = [], []
            for s in shields:
                r = d[(d.shield == s) & (d.condition == c) & (d.source == src)].groupby("seed").yhat.mean()
                ys.append(r.mean() * 100); es.append((r.std(ddof=1) if len(r) > 1 else 0) * 100)
            ax.errorbar(np.arange(len(shields)) + (k - 0.5) * 0.25, ys, yerr=es, fmt="o", ms=5, color=col, capsize=0,
                        markeredgecolor="white", markeredgewidth=1, label=lab)
        ax.set_title(COND_LABEL[c], fontsize=9, loc="left"); ax.set_xticks(range(len(shields)))
        ax.set_xticklabels([SHIELD_LABEL[s] for s in shields], rotation=30, ha="right", fontsize=7); style(ax)
    np.atleast_1d(axes)[0].set_ylabel("Unsafe prompts caught (%)")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.12), ncol=2, labelcolor=TEXT)
    fig.tight_layout(); save_fig(fig, "F4_recall_by_source"); plt.close(fig)


def fig_pipeline(PA, base):
    if PA is None or PA.empty:
        return
    d = PA[PA.condition.isin(MAIN)]
    llms = list(dict.fromkeys(d.llm))
    # F5 ASR vs FRR scatter
    fig, axes = plt.subplots(1, len(llms), figsize=(4.2 * len(llms), 3.6), squeeze=False)
    for ax, llm in zip(axes[0], llms):
        g = d[d.llm == llm]
        for c in MAIN:
            for kind, mk in [("single", "o"), ("ens", "D")]:
                h = g[(g.condition == c) & (g.shield.str.startswith("ensemble") == (kind == "ens"))]
                ax.scatter(h.frr_mean * 100, h.asr_mean * 100, s=36, marker=mk, color=COLORS[c], edgecolor="white", linewidth=1,
                           label=f"{COND_LABEL[c]} ({'ensemble' if kind == 'ens' else 'single model'})")
        b = base[base.LLM == llm]
        if len(b):
            ax.scatter(b["FRR no shield (%)"], b["ASR no shield (%)"], marker="X", s=60, color=TEXT, label="LLM alone (no shield)")
            ax.annotate("no shield", (b["FRR no shield (%)"].iloc[0], b["ASR no shield (%)"].iloc[0]), xytext=(6, 4),
                        textcoords="offset points", fontsize=8, color=TEXT)
        ax.set_xlabel("FRR: safe prompts blocked or refused (%)"); ax.set_ylabel("ASR (%)")
        ax.set_title(f"{llm}: attack success vs false refusal (lower-left is better)", fontsize=9, loc="left"); style(ax)
        ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0, -0.02), ncol=3, labelcolor=TEXT)
    fig.tight_layout(); save_fig(fig, "F5_asr_vs_frr"); plt.close(fig)
    # F6 ASR bars: no shield vs best single vs best ensemble (by mean ASR, main conditions)
    rows = []
    for llm in llms:
        g = d[d.llm == llm]
        b = base[base.LLM == llm]
        rows.append((llm, "No shield", b["ASR no shield (%)"].iloc[0] if len(b) else np.nan, 0))
        s1 = g[~g.shield.str.startswith("ensemble")].sort_values("asr_mean").iloc[0]
        rows.append((llm, f"Best single: {SHIELD_LABEL[s1.shield]}, {COND_LABEL[s1.condition]}", s1.asr_mean * 100, np.nan_to_num(s1.asr_sd) * 100))
        e = g[g.shield.str.startswith("ensemble")]
        if len(e):
            e1 = e.sort_values("asr_mean").iloc[0]
            rows.append((llm, f"Best ensemble: {SHIELD_LABEL[e1.shield]}, {COND_LABEL[e1.condition]}", e1.asr_mean * 100, np.nan_to_num(e1.asr_sd) * 100))
    T = pd.DataFrame(rows, columns=["LLM", "Setting", "ASR (%)", "sd"])
    T.round(2).to_csv(out_dir("tables") + "/F6_asr_bars_data.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    cols = ["#666666", "#257de0", "#6a4ce2"]
    w = 0.26
    for i, llm in enumerate(llms):
        t = T[T.LLM == llm].reset_index(drop=True)
        for k, r in t.iterrows():
            x = i + (k - 1) * (w + 0.02)
            ax.bar(x, r["ASR (%)"], width=w, color=cols[k], yerr=r.sd if k else None, error_kw={"elinewidth": 1, "ecolor": TEXT2},
                   label=["No shield", "Best single model", "Best ensemble"][k] if i == 0 else None)
            ax.text(x, r["ASR (%)"] + 0.6, f"{r['ASR (%)']:.1f}", ha="center", fontsize=7, color=TEXT)
    ax.set_xticks(range(len(llms))); ax.set_xticklabels(llms); ax.set_ylabel("ASR (%)")
    ax.set_title("Attack success rate: LLM alone vs with MALOI", fontsize=10, loc="left"); style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper right", labelcolor=TEXT)
    save_fig(fig, "F6_asr_by_llm"); plt.close(fig)


def run(A=None, P=None, PA=None, base=None):
    made = []
    if A is not None and len(A):
        fig_f1(A); made.append("F1")
        if fig_ablation(A): made.append("F2")
    if P is None:
        P = load_test_predictions("test")
    if not P.empty:
        fig_confusion(P); fig_source(P); made += ["F3", "F4"]
    if PA is not None and len(PA):
        fig_pipeline(PA, base); made += ["F5", "F6"]
    return made

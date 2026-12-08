"""Module 7 - figures (PNG 300 dpi + PDF) for the write-up. Every figure has a matching CSV table."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from m7lib import (load_test_predictions, out_dir, style, save_fig, COLORS, MODEL_COLORS, TEXT, TEXT2, GRID,
                   COND_LABEL, SHIELD_LABEL, SHIELD_ORDER, MODELS, LADDER, CFG)

MAIN = CFG["grids"]["main"]


COLLAPSE = 80.0   # means below this (%) are drawn as an off-scale marker so they don't squash the axis


def zoom_range(vals, errs):
    """Lower axis limit from the non-collapsed results only (y-axis does NOT start at 0: stated on every figure)."""
    v = [(a - b) for a, b in zip(vals, errs) if a >= COLLAPSE]
    lo = np.floor(min(v) - 1.0) if v else 0
    return max(lo, 0), 100.4


def plot_points(ax, x, y, e, color, lo, label=None, horizontal=False, ms=6, note=True):
    """Dots with sd bars clipped to the axis; collapsed points -> arrow marker at the axis edge + value label."""
    x, y, e = np.asarray(x, float), np.asarray(y, float), np.asarray(e, float)
    ok = y >= COLLAPSE
    lower = np.clip(y - e, lo, None)
    upper = np.clip(y + e, None, 100)
    err = [y[ok] - lower[ok], upper[ok] - y[ok]]
    args = dict(fmt="o", ms=ms, color=color, ecolor=color, elinewidth=1.5, capsize=0, markeredgecolor="white",
                markeredgewidth=1, label=label, zorder=3)
    if horizontal:
        ax.errorbar(y[ok], x[ok], xerr=err, **args)
    else:
        ax.errorbar(x[ok], y[ok], yerr=err, **args)
    for xi, yi, ei in zip(x[~ok], y[~ok], e[~ok]):
        if not note:
            ax.plot(lo + 0.15, xi, marker="<", ms=ms + 2, color=color, markeredgecolor="white", clip_on=False, zorder=4)
            continue
        txt = f"collapsed\n{yi:.1f} ± {ei:.1f}"
        if horizontal:
            ax.plot(lo + 0.15, xi, marker="<", ms=ms + 2, color=color, markeredgecolor="white", clip_on=False, zorder=4)
            ax.annotate(txt, (lo + 0.15, xi), xytext=(8, 0), textcoords="offset points", va="center", fontsize=6.5, color=TEXT)
        else:
            ax.plot(xi, lo + 0.15, marker="v", ms=ms + 2, color=color, markeredgecolor="white", clip_on=False, zorder=4)
            ax.annotate(txt, (xi, lo + 0.15), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=6.5, color=TEXT)
    if label and not ok.any():   # keep the legend entry even if every point is off-scale
        ax.errorbar([], [], yerr=[], **args)


def axis_note(ax, lo, horizontal=False):
    msg = f"Axis starts at {lo:.0f}%, not 0. ▼ = off-scale (model collapsed)."
    ax.text(1.0, -0.02 if not horizontal else -0.16, msg, transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color=TEXT2)


def fig_f1(A):
    d = A[A.condition.isin(MAIN)]
    groups = [("Single models", [m for m in MODELS], lambda s: SHIELD_LABEL[s]),
              ("Ensemble (mBERT + DistilmBERT + XLM-R)", [s for s in SHIELD_ORDER if s.startswith("ensemble-")],
               lambda s: SHIELD_LABEL[s].replace("Ens. ", "")),
              ("Ensemble with warm-up XLM-R", [s for s in SHIELD_ORDER if s.startswith("ensemble_wu-")],
               lambda s: SHIELD_LABEL[s].replace("Ens. WU ", ""))]
    pos, ticks, labels, heads, x = {}, [], [], [], 0.0
    for gname, members, lab in groups:
        members = [s for s in members if s in set(d.shield)]
        if not members:
            continue
        g0 = x
        for s in members:
            pos[s] = x; ticks.append(x); labels.append(lab(s)); x += 1
        heads.append((gname, g0, x - 1)); x += 0.8
    allv = [(r.f1_mean * 100, np.nan_to_num(r.f1_sd) * 100) for r in d.itertuples() if r.shield in pos]
    lo, hi = zoom_range([a for a, _ in allv], [b for _, b in allv])
    fig, ax = plt.subplots(figsize=(9.0, 3.8))
    off = np.linspace(-0.22, 0.22, len(MAIN))
    for k, c in enumerate(MAIN):
        r = d[(d.condition == c) & d.shield.isin(pos)]
        plot_points(ax, [pos[s] + off[k] for s in r.shield], r.f1_mean * 100, np.nan_to_num(r.f1_sd) * 100,
                    COLORS[c], lo, label=COND_LABEL[c])
    ax.set_ylim(lo, hi); ax.set_xlim(-0.6, x - 0.4)
    wrap = lambda t: t.replace(" (", "\n(").replace("DistilmBERT", "Distil-\nmBERT")
    ax.set_xticks(ticks); ax.set_xticklabels([wrap(t) for t in labels], fontsize=7.5)
    for gname, a, b in heads:
        ax.text((a + b) / 2, hi + 0.15, gname, ha="center", va="bottom", fontsize=7.5, color=TEXT)
        if a > 0:
            ax.axvline(a - 0.9, color=GRID, lw=0.8)
    ax.set_ylabel("Test F1, unsafe class (%)")
    style(ax)
    ax.set_title("Test F1 by shield and training condition (mean ± sd over 3 seeds)", fontsize=10, loc="left", pad=30)
    ax.legend(frameon=False, fontsize=8, ncol=len(MAIN), loc="lower right", bbox_to_anchor=(1, 1.07), labelcolor=TEXT)
    ax.text(1.0, -0.2, f"Axis starts at {lo:.0f}%, not 0. ▼ = off-scale (model collapsed).", transform=ax.transAxes,
            ha="right", va="top", fontsize=6.5, color=TEXT2)
    fig.tight_layout(); save_fig(fig, "F1_f1_by_condition"); plt.close(fig)


def fig_ablation(A):
    models = [m for m in MODELS if set(LADDER) <= set(A[A.shield == m].condition)]   # only models with every rung
    d = A[A.condition.isin(LADDER) & A.shield.isin(models)]
    if not models:
        return False
    lo, hi = zoom_range(list(d.f1_mean * 100), list(np.nan_to_num(d.f1_sd) * 100))
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    x = np.arange(len(LADDER))
    ends = []
    for m in models:
        r = d[d.shield == m].set_index("condition").reindex(LADDER)
        y, e = r.f1_mean.values * 100, np.nan_to_num(r.f1_sd.values) * 100
        ax.plot(x, y, "-", lw=2, color=MODEL_COLORS[m], zorder=2)
        plot_points(ax, x, y, e, MODEL_COLORS[m], lo, label=SHIELD_LABEL[m])
        ends.append([y[-1], m])
    ends.sort()                                   # spread end labels so they never overlap
    gap = (hi - lo) * 0.07
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
    for ylab, m in ends:
        ax.annotate(SHIELD_LABEL[m], (x[-1], ylab), xytext=(10, 0), textcoords="offset points", va="center", fontsize=8, color=TEXT)
    ax.set_ylim(lo, hi); ax.set_xlim(-0.3, len(LADDER) - 0.4)
    ax.set_xticks(x); ax.set_xticklabels(["BINI-GWEN", "+ random\npositions", "+ regenerate\neach epoch", "+ variable length\n(= GWEN 2.0)"], fontsize=8)
    ax.set_ylabel("Test F1, unsafe class (%)"); style(ax)
    ax.set_title("GWEN 2.0 ablation: one change at a time (mean ± sd over 3 seeds)", fontsize=10, loc="left", pad=22)
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=len(models), labelcolor=TEXT)
    skipped = [SHIELD_LABEL[m] for m in MODELS if m not in models]
    note = f"Axis starts at {lo:.0f}%, not 0."
    if skipped:
        note += f" Not shown (no ablation runs): {', '.join(skipped)}."
    ax.text(1.0, -0.2, note, transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color=TEXT2)
    fig.tight_layout(); save_fig(fig, "F2_ablation"); plt.close(fig)
    return True


def fig_confusion(P):
    shields = [s for s in MODELS + ["ensemble-soft", "ensemble_wu-soft"] if s in set(P.shield)]
    conds = [c for c in MAIN if c in set(P.condition)]
    fig, axes = plt.subplots(len(conds), len(shields), figsize=(1.75 * len(shields) + 0.6, 1.8 * len(conds)), squeeze=False)
    for i, c in enumerate(conds):
        for j, s in enumerate(shields):
            ax = axes[i, j]
            g = P[(P.shield == s) & (P.condition == c)]
            ns = max(g.seed.nunique(), 1)
            cm = np.array([[((g.y == a) & (g.yhat == b)).sum() / ns for b in (1, 0)] for a in (1, 0)])
            ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(cm.sum(), 1) * 0.6)
            for (a, b), v in np.ndenumerate(cm):
                ax.text(b, a, f"{v:.0f}", ha="center", va="center", fontsize=9,
                        color="white" if v > cm.sum() * 0.35 else TEXT, fontweight="bold" if a != b and v > 100 else None)
            ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.tick_params(length=0)
            ax.set_xticklabels(["unsafe", "safe"] if i == len(conds) - 1 else ["", ""], fontsize=7, color=TEXT2)
            ax.set_yticklabels(["unsafe", "safe"] if j == 0 else ["", ""], fontsize=7, color=TEXT2)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(SHIELD_LABEL[s].replace("Ens. WU soft", "Ens. soft\n(warm-up)").replace("XLM-R (warm-up)", "XLM-R\n(warm-up)"),
                             fontsize=8.5, color=TEXT)
            if j == 0:
                ax.set_ylabel(f"{COND_LABEL[c]}\ntrue label", fontsize=8, color=TEXT2)
            if i == len(conds) - 1:
                ax.set_xlabel("predicted", fontsize=7, color=TEXT2)
    fig.suptitle("Confusion matrices on the test set (mean counts over 3 seeds)", fontsize=10, x=0.02, ha="left", color=TEXT)
    fig.tight_layout(); save_fig(fig, "F3_confusion_matrices"); plt.close(fig)


def fig_source(P):
    shields_all = MODELS + ["ensemble-soft", "ensemble_wu-soft"]
    d = P[(P.y == 1) & P.condition.isin(MAIN) & P.shield.isin(shields_all)]
    if d.empty or d.source.nunique() < 2:
        return
    shields = [s for s in shields_all if s in set(d.shield)]
    srcs = [("bini_original", "#257de0", "BINI-original unsafe prompts"), ("alert_taglish_new", "#f47230", "New ALERT-Taglish unsafe prompts")]
    stats = {}
    for c in MAIN:
        for s in shields:
            for src, _, _ in srcs:
                r = d[(d.shield == s) & (d.condition == c) & (d.source == src)].groupby("seed").yhat.mean()
                if len(r):
                    stats[(c, s, src)] = (r.mean() * 100, (r.std(ddof=1) if len(r) > 1 else 0) * 100)
    lo, _ = zoom_range([v[0] for v in stats.values()], [v[1] for v in stats.values()])
    fig, axes = plt.subplots(len(MAIN), 1, figsize=(4.6, 6.6), sharex=True)   # stacked vertically (one panel per condition)
    ypos = np.arange(len(shields))[::-1]
    for ax, c in zip(np.atleast_1d(axes), MAIN):
        for k, (src, col, lab) in enumerate(srcs):
            keep = [(yy, *stats[(c, s, src)]) for yy, s in zip(ypos, shields) if (c, s, src) in stats]
            if keep:
                yy, m, e = zip(*keep)
                plot_points(ax, np.array(yy) + (0.5 - k) * 0.28, m, e, col, lo, label=lab, horizontal=True, ms=5, note=False)
        for yy, sh in zip(ypos, shields):           # one combined label per collapsed shield (avoids overlap)
            vals = [stats[(c, sh, src)] for src, _, _ in srcs if (c, sh, src) in stats]
            if vals and min(v[0] for v in vals) < COLLAPSE:
                ax.annotate("collapsed: " + " / ".join(f"{v[0]:.0f}±{v[1]:.0f}" for v in vals) + "%", (lo, yy),
                            xytext=(14, 0), textcoords="offset points", va="center", fontsize=6.5, color=TEXT)
        ax.set_xlim(lo, 100.4); ax.set_title(COND_LABEL[c], fontsize=9, loc="left", pad=4)
        style(ax); ax.yaxis.grid(False); ax.xaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_yticks(ypos); ax.set_yticklabels([SHIELD_LABEL[s].replace("Ens. WU soft", "Ens. soft (warm-up)") for s in shields], fontsize=7.5)
    np.atleast_1d(axes)[-1].set_xlabel("Unsafe prompts caught (%)", fontsize=8)
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=6.5, loc="upper left", bbox_to_anchor=(0.0, 0.978), ncol=2, labelcolor=TEXT, columnspacing=1.0, handletextpad=0.3)
    fig.suptitle("Recall by prompt source (mean ± sd over 3 seeds)", fontsize=10, x=0.01, y=0.995, ha="left", color=TEXT)
    fig.text(0.99, 0.005, f"Axis starts at {lo:.0f}%, not 0. ◀ = off-scale (model collapsed).", ha="right", fontsize=6.5, color=TEXT2)
    fig.tight_layout(rect=[0, 0.02, 1, 0.955], h_pad=1.2); save_fig(fig, "F4_recall_by_source"); plt.close(fig)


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

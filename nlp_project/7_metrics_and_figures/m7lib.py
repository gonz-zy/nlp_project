"""Shared loading, statistics and output helpers for module 7.

Input folders can be overridden with environment variables (used for testing):
  M7_PRED_DIRS (os.pathsep-separated), M7_JUDG_DIR, M7_OUT
"""
import glob, os, sys
import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import load_config, out, parse_pred_name, binary_metrics  # noqa: E402

CFG = load_config()
SEED_BOOT = 12345
N_BOOT = 1000
MODELS = list(CFG["models"])
ENS = [f"ensemble-{r}" for r in CFG["ensemble"]["rules"]] + [f"ensemble_wu-{r}" for r in CFG["ensemble"]["rules"]]  # Dec 7: + warm-up variant
SHIELD_ORDER = MODELS + ENS
COND_ORDER = CFG["grids"]["main"] + CFG["grids"]["ablation"]
COND_LABEL = {"none": "No noise", "bini": "BINI-GWEN", "gwen2": "GWEN 2.0", "abl_randpos": "+ random positions",
              "abl_randpos_epoch": "+ regenerate each epoch", "gwen2_len5": "GWEN 2.0 (5 words)",
              "gwen2_len20": "GWEN 2.0 (20 words)"}
SHIELD_LABEL = {"mbert": "mBERT", "distilmbert": "DistilmBERT", "xlmr": "XLM-R", "xlmr_wu": "XLM-R (warm-up)",
                "ensemble-soft": "Ens. soft", "ensemble-majority": "Ens. majority",
                "ensemble-weighted": "Ens. weighted", "ensemble-soft_tuned": "Ens. soft (tuned t)",
                "ensemble_wu-soft": "Ens. WU soft", "ensemble_wu-majority": "Ens. WU majority",
                "ensemble_wu-weighted": "Ens. WU weighted", "ensemble_wu-soft_tuned": "Ens. WU soft (tuned t)"}
LADDER = ["bini", "abl_randpos", "abl_randpos_epoch", "gwen2"]


def pred_dirs():
    env = os.environ.get("M7_PRED_DIRS")
    if env:
        return env.split(os.pathsep)
    return [os.path.dirname(out("3_training", "predictions", "x")), os.path.dirname(out("4_ensemble", "predictions", "x"))]


def judg_dir():
    return os.environ.get("M7_JUDG_DIR") or os.path.dirname(out("6_refusal_detection", "x"))


def out_dir(sub):
    base = os.environ.get("M7_OUT") or os.path.dirname(out("7_metrics_and_figures", "x"))
    d = os.path.join(base, sub)
    os.makedirs(d, exist_ok=True)
    return d


def load_test_predictions(split="test"):
    """Long table: shield, condition, seed, id, safe, p_unsafe, pred_safe (+ source)."""
    test = pd.read_csv(out("1_dataset", f"{split}.csv"), encoding="utf-8", keep_default_na=False)[["id", "source"]]
    parts = []
    for d in pred_dirs():
        for f in glob.glob(os.path.join(d, f"*__{split}.csv")):
            m, c, s, _ = parse_pred_name(os.path.basename(f))
            x = pd.read_csv(f)
            x["shield"], x["condition"], x["seed"] = m, c, s
            parts.append(x)
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True).merge(test, on="id", how="left")
    df["y"] = (df.safe == 0).astype(int)                 # 1 = unsafe (positive class)
    df["yhat"] = (df.pred_safe == 0).astype(int)
    return df


def load_judgments():
    res = {}
    for f in sorted(glob.glob(os.path.join(judg_dir(), "judgments_*.csv"))):
        llm = os.path.basename(f)[len("judgments_"):-4]
        res[llm] = pd.read_csv(f, encoding="utf-8", keep_default_na=False)
    return res


def boot_weights(n, rng_seed=SEED_BOOT, B=N_BOOT):
    return np.random.default_rng(rng_seed).multinomial(n, np.full(n, 1 / n), size=B)


def f1_from(tp, fp, fn):
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0); rec = np.where(tp + fn > 0, tp / (tp + fn), 0)
        return np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0)


def boot_ci_seedmean(Y, YH, metric, W):
    """Y, YH: (seeds, n) 0/1 arrays on the same test items. Bootstrap the SEED-MEAN of a metric."""
    vals = []
    for y, yh in zip(Y, YH):
        tp = W @ ((y == 1) & (yh == 1)); fp = W @ ((y == 0) & (yh == 1))
        fn = W @ ((y == 1) & (yh == 0)); tn = W @ ((y == 0) & (yh == 0))
        if metric == "f1":
            v = f1_from(tp, fp, fn)
        elif metric == "accuracy":
            v = (tp + tn) / W.sum(1)
        elif metric == "recall":
            v = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), 0)
        vals.append(v)
    m = np.mean(vals, axis=0)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def boot_ci_rate(E, W):
    """E: (seeds, n) 0/1 event indicators; bootstrap the seed-mean rate."""
    m = np.mean([W @ e / W.sum(1) for e in E], axis=0)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def mcnemar(correct_a, correct_b):
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n01 = int((a & ~b).sum()); n10 = int((~a & b).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, float(p)


def fmt_pm(m, s, pct=True, d=2):
    k = 100 if pct else 1
    return f"{m * k:.{d}f} ± {s * k:.{d}f}" if s == s else f"{m * k:.{d}f}"


def write_table(df, name, sub="tables", note=None):
    """Write CSV + Markdown copy."""
    d = out_dir(sub)
    df.to_csv(os.path.join(d, name + ".csv"), index=False)
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join("" if (isinstance(v, float) and v != v) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    with open(os.path.join(d, name + ".md"), "w", encoding="utf-8") as f:
        if note:
            f.write(note.strip() + "\n\n")
        f.write("\n".join(lines) + "\n")


# ---- figure style (palette validated with the dataviz validator: CVD + normal-vision checks pass)
COLORS = {"none": "#257de0", "bini": "#f47230", "gwen2": "#00b894", "abl_randpos": "#f2a600",
          "abl_randpos_epoch": "#ee7fac", "gwen2_len5": "#6a4ce2", "gwen2_len20": "#008a17"}
MODEL_COLORS = {"mbert": "#257de0", "distilmbert": "#f47230", "xlmr": "#00b894", "xlmr_wu": "#d6336c", "ensemble": "#6a4ce2"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    ax.title.set_color(TEXT); ax.xaxis.label.set_color(TEXT2); ax.yaxis.label.set_color(TEXT2)


def save_fig(fig, name):
    d = out_dir("figures")
    fig.savefig(os.path.join(d, name + ".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(d, name + ".pdf"), bbox_inches="tight", facecolor="white")

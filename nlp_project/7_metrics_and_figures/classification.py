"""Module 7 - classification metrics for every shield on the TEST set.

Tables:
  C1_per_run_metrics        every model/ensemble x condition x seed
  C2_main_results           mean ± sd over seeds + bootstrap 95% CI (seed-mean), main conditions
  C3_ablation               GWEN 2.0 ablation ladder
  C4_by_source              recall on BINI-original unsafe vs the 500 new ALERT-Taglish unsafe prompts
  C5_mcnemar                McNemar exact tests between key configurations (per seed)
"""
import numpy as np
import pandas as pd
from m7lib import (load_test_predictions, binary_metrics, boot_weights, boot_ci_seedmean, mcnemar, write_table,
                   fmt_pm, SHIELD_ORDER, COND_ORDER, COND_LABEL, SHIELD_LABEL, LADDER, MODELS, ENS, CFG)


def run():
    P = load_test_predictions("test")
    if P.empty:
        print("no predictions yet"); return {}
    # ---- C1 per run
    rows = []
    for (sh, c, s), g in P.groupby(["shield", "condition", "seed"]):
        rows.append({"shield": sh, "condition": c, "seed": s, **binary_metrics(g.y.values, g.yhat.values)})
    C1 = pd.DataFrame(rows)
    C1["_o"] = C1.shield.map({k: i for i, k in enumerate(SHIELD_ORDER)}) * 100 + C1.condition.map({k: i for i, k in enumerate(COND_ORDER)})
    C1 = C1.sort_values(["_o", "seed"]).drop(columns="_o")
    write_table(C1.round(4), "C1_per_run_metrics", note="Test-set metrics per run. Positive class = UNSAFE.")

    # ---- C2 aggregate with bootstrap CIs
    ids = sorted(P.id.unique()); W = boot_weights(len(ids))
    agg = []
    for (sh, c), g in P.groupby(["shield", "condition"]):
        piv_y = g.pivot(index="id", columns="seed", values="y").loc[ids]
        piv_h = g.pivot(index="id", columns="seed", values="yhat").loc[ids]
        Y, YH = piv_y.values.T, piv_h.values.T
        m = C1[(C1.shield == sh) & (C1.condition == c)]
        r = {"shield": sh, "condition": c, "n_seeds": len(m)}
        for k in ("accuracy", "precision", "recall", "f1", "macro_f1"):
            r[f"{k}_mean"], r[f"{k}_sd"] = m[k].mean(), (m[k].std(ddof=1) if len(m) > 1 else np.nan)
        r["f1_ci_low"], r["f1_ci_high"] = boot_ci_seedmean(Y, YH, "f1", W)
        r["acc_ci_low"], r["acc_ci_high"] = boot_ci_seedmean(Y, YH, "accuracy", W)
        agg.append(r)
    A = pd.DataFrame(agg)
    A.to_csv(__import__("m7lib").out_dir("tables") + "/C2_all_configs_raw.csv", index=False)

    def pretty(df):
        return pd.DataFrame({
            "Shield": df.shield.map(SHIELD_LABEL), "Condition": df.condition.map(COND_LABEL), "Seeds": df.n_seeds,
            "Accuracy (%)": [fmt_pm(a, b) for a, b in zip(df.accuracy_mean, df.accuracy_sd)],
            "Precision (%)": [fmt_pm(a, b) for a, b in zip(df.precision_mean, df.precision_sd)],
            "Recall (%)": [fmt_pm(a, b) for a, b in zip(df.recall_mean, df.recall_sd)],
            "F1 (%)": [fmt_pm(a, b) for a, b in zip(df.f1_mean, df.f1_sd)],
            "F1 95% CI": [f"[{l * 100:.2f}, {h * 100:.2f}]" for l, h in zip(df.f1_ci_low, df.f1_ci_high)],
            "Macro-F1 (%)": [fmt_pm(a, b) for a, b in zip(df.macro_f1_mean, df.macro_f1_sd)]})
    order = lambda df: df.assign(_a=df.shield.map({k: i for i, k in enumerate(SHIELD_ORDER)}),
                                 _b=df.condition.map({k: i for i, k in enumerate(COND_ORDER)})).sort_values(["_a", "_b"])
    main = order(A[A.condition.isin(CFG["grids"]["main"])])
    write_table(pretty(main), "C2_main_results",
                note="Test set, mean ± sd over seeds; 95% CI = bootstrap (1,000 resamples of test prompts) of the seed-mean F1. Positive class = UNSAFE.")

    # ---- C3 ablation ladder (single models)
    abl = order(A[A.condition.isin(LADDER + ["gwen2_len5", "gwen2_len20"]) & A.shield.isin(MODELS)])
    if abl.condition.nunique() > 3:
        write_table(pretty(abl), "C3_ablation",
                    note="GWEN 2.0 ablation, one factor at a time: BINI-GWEN -> + random positions -> + regenerate each epoch -> + variable length (= GWEN 2.0). Fixed 5/20 words = length sensitivity.")

    # ---- C4 by source: detection rate (recall) on unsafe prompts per source
    src = []
    for (sh, c), g in P[P.y == 1].groupby(["shield", "condition"]):
        r = {"Shield": SHIELD_LABEL.get(sh, sh), "Condition": COND_LABEL.get(c, c)}
        for s_name, s_lab in [("bini_original", "Recall BINI-original unsafe (%)"), ("alert_taglish_new", "Recall new ALERT-Taglish unsafe (%)")]:
            per_seed = g[g.source == s_name].groupby("seed").yhat.mean()
            r[s_lab] = fmt_pm(per_seed.mean(), per_seed.std(ddof=1) if len(per_seed) > 1 else np.nan)
            r["n_" + s_name] = int((g.source == s_name).sum() / max(g.seed.nunique(), 1))
        src.append(r)
    write_table(pd.DataFrame(src), "C4_by_source",
                note="Share of unsafe test prompts caught, by source (mean ± sd over seeds). A much higher rate on the new prompts can mean the classifier learned their writing style.")

    # ---- C5 McNemar
    key = lambda sh, c, s: P[(P.shield == sh) & (P.condition == c) & (P.seed == s)].set_index("id").loc[ids]
    have = set(zip(P.shield, P.condition, P.seed))
    tests = []
    pairs = [("none", "bini"), ("bini", "gwen2"), ("none", "gwen2")] + list(zip(LADDER[:-1], LADDER[1:])) + \
            [("gwen2", "gwen2_len5"), ("gwen2", "gwen2_len20")]
    for m in MODELS:
        for a, b in pairs:
            for s in CFG["seeds"]:
                if (m, a, s) in have and (m, b, s) in have:
                    A_, B_ = key(m, a, s), key(m, b, s)
                    n01, n10, pv = mcnemar(A_.y == A_.yhat, B_.y == B_.yhat)
                    tests.append({"comparison": f"{COND_LABEL[a]} vs {COND_LABEL[b]}", "shield": SHIELD_LABEL[m], "seed": s,
                                  "acc_A": round((A_.y == A_.yhat).mean() * 100, 2), "acc_B": round((B_.y == B_.yhat).mean() * 100, 2),
                                  "A_right_B_wrong": n01, "A_wrong_B_right": n10, "p_value": round(pv, 4), "p<0.05": pv < 0.05})
    # best single member (by validation F1 is not stored here -> by test-free rule: highest val F1 in runs.csv) vs ensembles
    try:
        runs = pd.read_csv(__import__("m7lib").out("3_training", "runs.csv"))
    except FileNotFoundError:
        runs = None
    for c in COND_ORDER:
        for s in CFG["seeds"]:
            members = [m for m in MODELS if (m, c, s) in have]
            if len(members) < 3:
                continue
            if runs is not None and len(runs[(runs.condition == c) & (runs.seed == s)]):
                rr = runs[(runs.condition == c) & (runs.seed == s) & runs.model.isin(members)]
                best = rr.sort_values("val_f1").model.iloc[-1]
            else:
                best = members[0]
            for e in ENS:
                if (e, c, s) in have:
                    A_, B_ = key(best, c, s), key(e, c, s)
                    n01, n10, pv = mcnemar(A_.y == A_.yhat, B_.y == B_.yhat)
                    tests.append({"comparison": f"best single ({SHIELD_LABEL[best]}, by val F1) vs {SHIELD_LABEL[e]} [{COND_LABEL[c]}]",
                                  "shield": "-", "seed": s, "acc_A": round((A_.y == A_.yhat).mean() * 100, 2),
                                  "acc_B": round((B_.y == B_.yhat).mean() * 100, 2), "A_right_B_wrong": n01,
                                  "A_wrong_B_right": n10, "p_value": round(pv, 4), "p<0.05": pv < 0.05})
    T = pd.DataFrame(tests)
    if len(T):
        write_table(T, "C5_mcnemar", note="Exact McNemar tests on test-set correctness, per seed (no multiple-comparison correction applied; consider Holm if many tests are reported).")
    return {"A": A, "C1": C1}


if __name__ == "__main__":
    run()

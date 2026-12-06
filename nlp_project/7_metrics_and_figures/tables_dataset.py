"""Module 7 - dataset / method tables: split statistics, cleaning stages, noise-source check,
refusal-rule validation, training setup."""
import os
import pandas as pd
from m7lib import out, write_table


def run():
    made = []
    for src, name, note in [
        (out("1_dataset", "dataset_stats.csv"), "T1_dataset_splits", "Dataset after cleaning and adding 500 new prompts; 70/20/10 stratified, near-duplicate-grouped split (seed 42)."),
        (out("1_dataset", "cleaning_summary.csv"), "T2_cleaning_stages", "Row counts at each cleaning stage (safe = 1, unsafe = 0)."),
        (out("2_noise", "noise_source_check.csv"), "T3_noise_source_check", "Evidence that the fake-news corpus is BINI's GWEN noise source."),
        (out("6_refusal_detection", "rule_validation_bini.csv"), "T4_refusal_rules_vs_bini_labels", "Keyword refusal rules vs. the seniors' human labels (response_safe)."),
    ]:
        if os.path.exists(src):
            write_table(pd.read_csv(src), name, note=note); made.append(name)
    runs = out("3_training", "runs.csv")
    if os.path.exists(runs):
        r = pd.read_csv(runs)
        t = r.groupby(["model", "condition"]).agg(runs=("seed", "count"), train_time_min_mean=("train_time_min", "mean"),
                                                  device=("device", "first"), precision=("precision", "first"),
                                                  train_truncated=("train_truncated", "first"),
                                                  test_truncated=("test_truncated", "first")).reset_index().round(2)
        write_table(t, "T5_training_runs", note="Training runs: count, mean training time, hardware, prompts truncated at max_length.")
        made.append("T5_training_runs")
    return made


if __name__ == "__main__":
    print(run())

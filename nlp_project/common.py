"""Shared helpers: config loading, paths, metrics. Every module imports this."""
import os, sys
import yaml
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))          # .../nlp_project


def load_config():
    with open(os.path.join(ROOT, "config.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


def p(*parts):
    """Path relative to nlp_project/."""
    return os.path.normpath(os.path.join(ROOT, *parts))


def out(module, *parts):
    """Path inside a module's output/ folder (created if missing)."""
    d = p(module, "output", *parts[:-1]) if len(parts) > 1 else p(module, "output")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, parts[-1]) if parts else d


def pred_name(model, condition, seed, split):
    return f"{model}__{condition}__seed{seed}__{split}.csv"


def parse_pred_name(fname):
    model, condition, seed, split = fname[:-4].split("__")
    return model, condition, int(seed.replace("seed", "")), split


def binary_metrics(y_unsafe, pred_unsafe):
    """Metrics with UNSAFE as the positive class. Inputs are 0/1 arrays (1 = unsafe)."""
    y, yhat = np.asarray(y_unsafe), np.asarray(pred_unsafe)
    tp = int(((y == 1) & (yhat == 1)).sum()); tn = int(((y == 0) & (yhat == 0)).sum())
    fp = int(((y == 0) & (yhat == 1)).sum()); fn = int(((y == 1) & (yhat == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    # safe-class F1 for macro F1
    ps = tn / (tn + fn) if tn + fn else 0.0
    rs = tn / (tn + fp) if tn + fp else 0.0
    f1s = 2 * ps * rs / (ps + rs) if ps + rs else 0.0
    return {"accuracy": (tp + tn) / len(y), "precision": prec, "recall": rec, "f1": f1,
            "macro_f1": (f1 + f1s) / 2, "tp": tp, "tn": tn, "fp": fp, "fn": fn}


if __name__ == "__main__":
    print(load_config())

"""Module 8 (demo) - retrain the three ensemble members once and KEEP their weights.

The main grid (module 3) did not save model weights (config.yaml: checkpoint_dir = null).
This script re-runs the same training for the "Ens. WU" members, no noise, seed 1:
    mbert, distilmbert, xlmr_wu
and saves each fine-tuned model + tokenizer to 8_demo/models/<model>__none__seed1/.

It does NOT touch the paper's results: predictions go to 3_training/output/demo_predictions/
and the run log to 3_training/output/demo_runs.csv (both git-ignored).

Run on the training PC (GPU):  python 8_demo/train_demo_models.py
Then copy the 8_demo folder (with models/) to the demo laptop and run demo.py there.
"""
import os, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "3_training"))
from common import load_config, out, pred_name, binary_metrics
from train import train_one

MEMBERS = ["mbert", "distilmbert", "xlmr_wu"]
CONDITION, SEED = "none", 1


def main():
    """Train each member, save its weights, and compare its test F1 with the main-grid run."""
    cfg = load_config()
    cfg["paths"]["checkpoint_dir"] = os.path.join(HERE, "models")      # keep weights (in memory only)
    for m in MEMBERS:
        if os.path.exists(os.path.join(HERE, "models", f"{m}__{CONDITION}__seed{SEED}", "config.json")):
            print(f"skip (weights exist): {m}")
            continue
        train_one(m, CONDITION, SEED, cfg, pred_dir="demo_predictions",
                  runs_file="demo_runs.csv", force=True)

    print("\nTest F1 (unsafe) - retrained demo model vs. main-grid run used in the paper:")
    for m in MEMBERS:
        f1 = {}
        for d in ("demo_predictions", "predictions"):
            f = out("3_training", d, pred_name(m, CONDITION, SEED, "test"))
            t = pd.read_csv(f)
            f1[d] = binary_metrics((t.safe == 0).astype(int), (t.p_unsafe >= 0.5).astype(int))["f1"]
        print(f"  {m:12s} demo {f1['demo_predictions']:.4f} | paper run {f1['predictions']:.4f}")


if __name__ == "__main__":
    main()

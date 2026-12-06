"""Module 3 - run many training runs in a row. Finished runs are skipped, so it is safe to stop and restart.

Examples (from inside nlp_project/):
    python 3_training/run_grid.py --dry-run                     # list the runs, train nothing
    python 3_training/run_grid.py --time-one                    # train ONE run (mbert/none/seed1) to time it
    python 3_training/run_grid.py --grid main                   # the 27 main runs
    python 3_training/run_grid.py --grid ablation --models mbert
    python 3_training/run_grid.py --grid main --models xlmr --seeds 1 2
Smoke test on any machine (tiny model, few rows, separate output folder):
    python 3_training/run_grid.py --smoke
"""
import argparse, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from common import load_config, out, pred_name
from train import train_one

ap = argparse.ArgumentParser()
ap.add_argument("--grid", choices=["main", "ablation", "all"], default="main")
ap.add_argument("--models", nargs="+"); ap.add_argument("--seeds", nargs="+", type=int)
ap.add_argument("--conditions", nargs="+", help="override the grid's condition list")
ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--time-one", action="store_true")
ap.add_argument("--smoke", action="store_true", help="tiny random model + 40 rows; writes to smoke_* files")
a = ap.parse_args()

cfg = load_config()
models = a.models or list(cfg["models"])
seeds = a.seeds or cfg["seeds"]
conds = a.conditions or (cfg["grids"]["main"] + cfg["grids"]["ablation"] if a.grid == "all" else cfg["grids"][a.grid])
runs = [(m, c, s) for c in conds for m in models for s in seeds]
kw = {}
if a.smoke:
    kw = dict(hf_model="hf-internal-testing/tiny-random-bert", limit=40, epochs=2,
              pred_dir="smoke_predictions", runs_file="smoke_runs.csv", force=True)
if a.time_one:
    runs = runs[:1]

todo = [r for r in runs if a.smoke or not all(os.path.exists(out("3_training", "predictions", pred_name(*r, s))) for s in ("val", "test"))]
print(f"{len(runs)} runs in this selection, {len(runs) - len(todo)} already done, {len(todo)} to do")
for r in todo:
    print("  ", *r)
if a.dry_run:
    sys.exit()

t0 = time.time()
for i, (m, c, s) in enumerate(todo, 1):
    print(f"\n##### run {i}/{len(todo)} | elapsed {(time.time() - t0) / 60:.1f} min")
    train_one(m, c, s, cfg, **kw)
print(f"\nall done in {(time.time() - t0) / 60:.1f} min")

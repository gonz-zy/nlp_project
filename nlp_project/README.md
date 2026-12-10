# Extending BINI: pipeline (`nlp_project/`)

A Tagalog/Taglish prompt shield study that extends BINI (Balajadia et al., 2024). The study has three
parts:
- **Classifiers:** mBERT, DistilmBERT and XLM-R, trained under three noise conditions (no noise,
  BINI-GWEN, GWEN 2.0), with an ablation of GWEN 2.0. A fourth variant, **XLM-R with warm-up**
  (`xlmr_wu`), was added on Dec 7 because plain XLM-R collapsed under GWEN 2.0 (see `3_training`).
- **Ensembles:** the three classifiers combined, in two families: the original
  (mBERT + DistilmBERT + XLM-R) and the warm-up family `ensemble_wu` (mBERT + DistilmBERT + XLM-R warm-up).
- **Full-pipeline safety:** ASR (attack success rate) and FRR (false refusal rate) against two target
  LLMs, both run **locally on Ollama**: **Llama 3.1 8B** (`llama3.1:8b`) and **Gemma 3 12B**
  (`gemma3:12b`). Why not BINI's Llama-3.3-70B: see `5_llm_responses/README.md`.

Every module reads only from earlier modules' `output/` folders.

## Status (Dec 8, 2026)
| # | Module | Does | Main output → used by | Status |
|---|---|---|---|---|
| 1 | `1_dataset` | provides the cleaned and split dataset, plus statistics | `train/val/test.csv` → 2, 3, 5 | ✅ done |
| 2 | `2_noise` | BINI-GWEN file and GWEN 2.0 code (fake-news noise corpus) | `noised_train_bini.csv`, `gwen.py` → 3 | ✅ done |
| 3 | `3_training` | fine-tunes the models × conditions × 3 seeds (**needs a GPU**) | `predictions/*.csv` → 4, 7 | ✅ done: 72 runs (Dec 7) |
| 4 | `4_ensemble` | soft / majority / weighted / tuned ensembles, no retraining | `predictions/ensemble*-*.csv` → 7 | ✅ done: both families |
| 5 | `5_llm_responses` | each LLM's response to all 1,554 test prompts, cached | `responses_{llm}.csv` → 6 | ✅ done: 1,554/1,554 each, 0 errors |
| 6 | `6_refusal_detection` | keyword rules + **team hand-labels** → refused / harmful | `judgments_{llm}.csv` → 7 | ✅ both LLMs labelled + finalized (Dec 8) |
| 7 | `7_metrics_and_figures` | all tables, figures and the results summary | `output/tables`, `output/figures` | ✅ done: all tables and figures, both LLMs |
| 8 | `8_demo` | live terminal demo: type a prompt, see each classifier and the majority vote (no LLM) | `models/` (local only) → `demo.py` | ✅ code ready |

Each module's `README.md` explains how it works and how to run it.

## Setup (once)
1. Install Python 3.10+.
2. Install **PyTorch** for your GPU from https://pytorch.org/get-started/locally/. RTX 50-series
   cards need the CUDA 12.8+ build.
3. `python -m pip install -r requirements.txt`
4. Check: `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`
5. For module 5: install **Ollama**, then `ollama pull llama3.1:8b` and `ollama pull gemma3:12b`.

No GPU? Use Google Colab with a GPU runtime: mount Drive, `cd` into this folder, and run the same
commands.

### Windows notes (from the Dec 7–8 run on Windows 11)
- Windows Smart App Control / Application Control may **block `pip.exe`** ("Permission denied").
  Always use `python -m pip ...` instead of `pip ...`.
- It can also block compiled **fontTools** files, which makes the figures fail with
  `ImportError: DLL load failed while importing bezierTools: An Application Control policy has
  blocked this file`. Fix: reinstall fontTools as pure Python:
  `python -m pip install --force-reinstall --no-deps --no-binary fonttools "fonttools==4.64.0"`
- Printing non-ASCII text to the console can raise `UnicodeEncodeError` (cp1252). Set
  `PYTHONIOENCODING=utf-8` if you write your own scripts that print Tagalog text.

## Run order (all commands from inside `nlp_project/`)
This is exactly what was run for the results in `7_metrics_and_figures/output/`.
```
python 3_training/run_grid.py --smoke          # 1-minute test that everything works
python 3_training/run_grid.py --time-one       # time 1 real run, then plan
python 3_training/run_grid.py --grid main      # main grid (resumable)
python 3_training/run_grid.py --grid ablation  # ablation grid (resumable)
#   (xlmr_wu was added to config.yaml on Dec 7 and run in both grids)

python 4_ensemble/ensemble.py                                                  # original family
python 4_ensemble/ensemble.py --members mbert,distilmbert,xlmr_wu --name ensemble_wu   # warm-up family

python 5_llm_responses/check_models.py         # what's available on Ollama / Groq
python 5_llm_responses/generate.py --llm llama --limit 20    # trial run
python 5_llm_responses/generate.py --llm llama               # full run (resumable)
python 5_llm_responses/generate.py --llm gemma
python 6_refusal_detection/detect.py --llm llama             # makes labeling sheets for groups A/B
#   ... team fills in the label_*.csv sheets ...
python 6_refusal_detection/finalize.py --llm llama           # (same for gemma)

python 7_metrics_and_figures/make_all.py       # tables + figures + results_summary.md
```

## Settings
All settings live in **`config.yaml`**: seeds, models, per-model overrides, hyperparameters,
conditions, ensemble members, LLM targets, `max_tokens`. Change them there, not in the scripts.
Changes made during the Dec 7 run (each is commented in `config.yaml`):
- `llm.targets.llama` → `ollama` / `llama3.1:8b` (the Groq key had no access to Llama-3.3-70B).
- `llm.targets.gemma` → `ollama` / `gemma3:12b`.
- `models.xlmr_wu` + `model_overrides.xlmr_wu: {lr_schedule: linear, warmup_ratio: 0.1}`.
- `ensemble.members_wu: [mbert, distilmbert, xlmr_wu]` (for the record; the command line above is
  what selects the members).

## Rules
- **Never put API keys in files** in this shared folder. Use the `GROQ_API_KEY` environment variable.
  (The seniors' `CODE/Colab Notebooks/response_generator.ipynb` contains a real Groq key; it was not
  used, and it should be revoked.)
- Don't edit `../DATASET/` or `../CODE/`; they are the record of the finished data work.
- Model weights are not saved by default because they are large. To keep them, set
  `paths.checkpoint_dir` to a folder **outside** Google Drive.

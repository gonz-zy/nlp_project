# Extending BINI: pipeline (`nlp_project/`)

A Tagalog/Taglish prompt shield study that extends BINI (Balajadia et al., 2024). The study has three
parts:
- **Classifiers:** mBERT, DistilmBERT and XLM-R, trained under three noise conditions (no noise,
  BINI-GWEN, GWEN 2.0), with an ablation of GWEN 2.0.
- **Ensembles:** the three classifiers combined.
- **Full-pipeline safety:** ASR (attack success rate) and FRR (false refusal rate) against two target
  LLMs, Llama-3.3-70B and Gemma.

Every module reads only from earlier modules' `output/` folders.

| # | Module | Does | Main output → used by | Status |
|---|---|---|---|---|
| 1 | `1_dataset` | provides the cleaned and split dataset, plus statistics | `train/val/test.csv` → 2, 3, 5 | ✅ done |
| 2 | `2_noise` | BINI-GWEN file and GWEN 2.0 code (fake-news noise corpus) | `noised_train_bini.csv`, `gwen.py` → 3 | ✅ done |
| 3 | `3_training` | fine-tunes 3 models × conditions × 3 seeds (**needs a GPU**) | `predictions/*.csv` → 4, 7 | to run |
| 4 | `4_ensemble` | soft / majority / weighted / tuned ensembles, no retraining | `predictions/ensemble-*.csv` → 7 | to run (seconds) |
| 5 | `5_llm_responses` | each LLM's response to all 1,554 test prompts, cached | `responses_{llm}.csv` → 6 | to run (API / Ollama) |
| 6 | `6_refusal_detection` | keyword rules + **team hand-labels** → refused / harmful | `judgments_{llm}.csv` → 7 | to run + label |
| 7 | `7_metrics_and_figures` | all tables, figures and the results summary | `output/tables`, `output/figures` | partly done (T1–T4) |

Modules 3 and 5 are independent, so **start both on day 1**: the GPU trains while the LLM responses
download. Each module's `README.md` explains how it works and how to run it.

## Setup (once)
1. Install Python 3.10+.
2. Install **PyTorch** for your GPU from https://pytorch.org/get-started/locally/. RTX 50-series
   cards need the CUDA 12.8+ build.
3. `pip install -r requirements.txt`
4. Check: `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`

No GPU? Use Google Colab with a GPU runtime: mount Drive, `cd` into this folder, and run the same
commands.

## Run order (all commands from inside `nlp_project/`)
```
python 3_training/run_grid.py --smoke          # 1-minute test that everything works
python 3_training/run_grid.py --time-one       # time 1 real run, then plan
python 3_training/run_grid.py --grid main      # 27 runs   (resumable)
python 3_training/run_grid.py --grid ablation  # optional, 36 runs (or --models mbert)
python 4_ensemble/ensemble.py

python 5_llm_responses/check_models.py         # what's available on Groq / Ollama
python 5_llm_responses/generate.py --llm llama --limit 20    # trial run
python 5_llm_responses/generate.py --llm llama               # full run (resumable)
python 5_llm_responses/generate.py --llm gemma
python 6_refusal_detection/detect.py --llm llama             # makes labeling sheets for groups A/B
#   ... team fills in the label_*.csv sheets ...
python 6_refusal_detection/finalize.py --llm llama           # (same for gemma)

python 7_metrics_and_figures/make_all.py       # tables + figures + results_summary.md
```

## Settings
All settings live in **`config.yaml`**: seeds, models, hyperparameters, conditions, LLM targets,
`max_tokens`. Change them there, not in the scripts. Settings that still need the group's
confirmation:
- **`llm.targets.gemma`**: the exact Gemma model, and whether it runs on Groq or locally on Ollama.
- `training.eval_checkpoint` (`last`, like BINI) and `training.max_length` (512, like BINI).

## Rules
- **Never put API keys in files** in this shared folder. Use the `GROQ_API_KEY` environment variable.
- Don't edit `../DATASET/`; it's the record of the finished data work.
- Model weights are not saved by default because they are large. To keep them, set
  `paths.checkpoint_dir` to a folder **outside** Google Drive.

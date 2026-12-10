# Module 8: Live prompt-shield demo (terminal)

This module is a classroom demo of the shield on its own, without any LLM. You type a prompt, and the terminal shows:

- each classifier's probability that the prompt is unsafe, and its verdict (mBERT, DistilmBERT, XLM-R warm-up);
- the **majority-vote ensemble**, which blocks a prompt if at least 2 of the 3 classifiers say UNSAFE (this is the final decision);
- the soft-vote ensemble (the average probability), for comparison;
- whether the prompt would be **BLOCKED** or **ALLOWED** through to the LLM.

The models are the "Ens. WU" members from the paper, trained on the no-noise data with seed 1, using the same settings as module 3.

## Files

| File | What it does |
|---|---|
| `train_demo_models.py` | Retrains the 3 models once on the GPU PC and **keeps their weights** in `models/`. The main grid did not save weights. This script does not change the paper's results: its predictions go to `3_training/output/demo_predictions/`. At the end it prints each model's test F1 next to the F1 of the paper's run. |
| `demo.py` | The interactive demo. Loads `models/` and classifies each prompt you type. Works offline. |
| `models/` | The fine-tuned weights (about 2.3 GB, not in git). |
| `train_log.txt` | Training output from the last run of `train_demo_models.py`. |

## Step 1: train on the GPU PC (about 21 min)

```
cd nlp_project
python 8_demo/train_demo_models.py
```

## Step 2: copy to the Mac

Copy the whole `nlp_project/8_demo/` folder, including `models/`, to the MacBook. Use a USB drive, AirDrop or Google Drive. `demo.py` only needs this folder.

## Step 3: set up the Mac once (needs internet)

```
cd 8_demo
python3 -m venv .venv
source .venv/bin/activate
pip install torch transformers
```

## Step 4: run the demo (offline is fine)

```
source .venv/bin/activate
python demo.py
```

- Type a prompt and press Enter.
- `examples` runs five sample prompts: the two from the introduction, the two error-analysis prompts, and one normal request.
- `quit` exits.
- `python demo.py --prompt "..."` classifies one prompt and exits.

On an Apple-silicon Mac the demo uses the Apple GPU (MPS) automatically. Loading takes a few seconds, and each prompt then takes well under a second.

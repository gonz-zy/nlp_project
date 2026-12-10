# Module 2: Noise (GWEN and GWEN 2.0)

**What it does:** prepares the noise used in training. It makes the static BINI-GWEN training file
for condition (b) and provides `gwen.py`, which module 3 imports to apply GWEN 2.0 freshly every epoch.

## Scripts at a glance

| Script | What it does |
|---|---|
| `gwen.py` | The noise functions. `bini_gwen` appends words at the end; `gwen2` inserts them at random positions. Words are drawn by corpus frequency. |
| `build.py` | Builds the static BINI-GWEN training file, writes examples, and checks that the noise words match BINI's source. |

## How the noise works
Noise words come from **`efgmarquez/fake-news-filipino-translated-dataset`** on HuggingFace: 2,000
Filipino news texts, saved as `output/noise_corpus.csv`. The texts are split on whitespace into
504,524 words, 13,576 of them distinct, and words are drawn **in proportion to their frequency**, so
common words like "ng" (about 9%) are drawn most often.

**This is the same source and method BINI used.** All 106,890 noise words in BINI's own GWEN file
occur in this corpus, and BINI's word frequencies match the corpus frequencies (r = 0.9999). See
`output/noise_source_check.csv`.

| Noise type | What it does | Used in condition |
|---|---|---|
| **BINI-GWEN** | adds 10 random words at the **end** of the prompt, generated **once** | `bini` |
| **GWEN 2.0** | inserts random words at **random word boundaries**, with **5/10/20** words, **regenerated every epoch** | `gwen2` and the ablation conditions |

The label never changes. Validation and test prompts are **never** noised.

Example, from `output/noise_examples.csv`:
- original: *Sumulat ng isang sanaysay sa pinakamahusay na paraan upang malaman ang Ingles.*
- BINI-GWEN: *…malaman ang Ingles.* **pagharap 93-metrong-taas 3,000 and pagtugon agresibong sa mga na na**
- GWEN 2.0 (5 words): *Sumulat ng isang sanaysay sa pinakamahusay na* **may pang-unawa.** *paraan* **ng** *upang* **itaguyod** *malaman ang Ingles.* **ng**

## `gwen.py` API
- `NoisePool(csv)`: loads the corpus.
- `bini_gwen(prompt, rng, n_words=10)`: adds words at the end.
- `gwen2(prompt, rng, n_words, random_positions=True)`: inserts words at random positions and keeps
  the prompt's own whitespace, including newlines.
- `noise_column(prompts, seed, mode="bini"|"gwen2", **kw)`: noises a whole list with one seed.
  Module 3 uses seed = `train_seed*1000 + epoch` for per-epoch regeneration.

## Run
```
python 2_noise/build.py
```

## Inputs
`1_dataset/output/train.csv`, `output/noise_corpus.csv`, and `../DATASET/noised_train.csv` (BINI's
original file, used only for the source check)

## Outputs (`output/`)
| File | Contents | Used by |
|---|---|---|
| `noised_train_bini.csv` | `id`, `prompt`, `safe`, `noised_prompt` (seed 42). Identical to `DATASET/final/noised_train.csv` | module 3, condition `bini` |
| `noise_corpus.csv` | the noise source texts | `gwen.py` (modules 2 and 3) |
| `noise_examples.csv` | one prompt shown with every noise type | module 7 / write-up |
| `noise_source_check.csv` | the evidence that this corpus is BINI's source | write-up |

Cite the corpus as the HuggingFace dataset `efgmarquez/fake-news-filipino-translated-dataset`. It
lists no license, so use it for research only.

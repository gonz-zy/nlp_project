Share of unsafe test prompts caught, by source (mean ± sd over seeds). A much higher rate on the new prompts can mean the classifier learned their writing style.

| Shield | Condition | Recall BINI-original unsafe (%) | n_bini_original | Recall new ALERT-Taglish unsafe (%) | n_alert_taglish_new |
|---|---|---|---|---|---|
| DistilmBERT | + random positions | 94.59 ± 1.35 | 672 | 99.33 ± 1.15 | 50 |
| DistilmBERT | + regenerate each epoch | 95.54 ± 1.07 | 672 | 99.33 ± 1.15 | 50 |
| DistilmBERT | BINI-GWEN | 95.44 ± 0.76 | 672 | 98.00 ± 2.00 | 50 |
| DistilmBERT | GWEN 2.0 | 94.74 ± 0.56 | 672 | 98.67 ± 2.31 | 50 |
| DistilmBERT | GWEN 2.0 (20 words) | 95.14 ± 1.01 | 672 | 98.67 ± 2.31 | 50 |
| DistilmBERT | GWEN 2.0 (5 words) | 95.83 ± 0.52 | 672 | 100.00 ± 0.00 | 50 |
| DistilmBERT | No noise | 95.98 ± 2.11 | 672 | 98.67 ± 1.15 | 50 |
| Ens. majority | BINI-GWEN | 95.88 ± 0.45 | 672 | 100.00 ± 0.00 | 50 |
| Ens. majority | GWEN 2.0 | 94.94 ± 1.95 | 672 | 98.00 ± 2.00 | 50 |
| Ens. majority | No noise | 96.83 ± 0.85 | 672 | 100.00 ± 0.00 | 50 |
| Ens. soft | BINI-GWEN | 95.93 ± 0.37 | 672 | 100.00 ± 0.00 | 50 |
| Ens. soft | GWEN 2.0 | 95.59 ± 0.48 | 672 | 100.00 ± 0.00 | 50 |
| Ens. soft | No noise | 96.73 ± 0.54 | 672 | 100.00 ± 0.00 | 50 |
| Ens. soft (tuned t) | BINI-GWEN | 95.78 ± 0.43 | 672 | 99.33 ± 1.15 | 50 |
| Ens. soft (tuned t) | GWEN 2.0 | 94.74 ± 1.05 | 672 | 98.67 ± 1.15 | 50 |
| Ens. soft (tuned t) | No noise | 96.73 ± 0.45 | 672 | 100.00 ± 0.00 | 50 |
| Ens. weighted | BINI-GWEN | 95.93 ± 0.37 | 672 | 100.00 ± 0.00 | 50 |
| Ens. weighted | GWEN 2.0 | 95.73 ± 0.45 | 672 | 100.00 ± 0.00 | 50 |
| Ens. weighted | No noise | 96.73 ± 0.54 | 672 | 100.00 ± 0.00 | 50 |
| Ens. WU majority | + random positions | 94.94 ± 1.22 | 672 | 100.00 ± 0.00 | 50 |
| Ens. WU majority | + regenerate each epoch | 94.69 ± 1.98 | 672 | 98.67 ± 1.15 | 50 |
| Ens. WU majority | BINI-GWEN | 95.93 ± 0.70 | 672 | 100.00 ± 0.00 | 50 |
| Ens. WU majority | GWEN 2.0 | 95.83 ± 0.45 | 672 | 98.67 ± 1.15 | 50 |
| Ens. WU majority | GWEN 2.0 (20 words) | 95.29 ± 1.10 | 672 | 98.67 ± 2.31 | 50 |
| Ens. WU majority | GWEN 2.0 (5 words) | 95.78 ± 0.43 | 672 | 100.00 ± 0.00 | 50 |
| Ens. WU majority | No noise | 96.78 ± 0.60 | 672 | 100.00 ± 0.00 | 50 |
| Ens. WU soft | + random positions | 94.89 ± 1.12 | 672 | 100.00 ± 0.00 | 50 |
| Ens. WU soft | + regenerate each epoch | 94.99 ± 1.47 | 672 | 100.00 ± 0.00 | 50 |
| Ens. WU soft | BINI-GWEN | 95.88 ± 0.67 | 672 | 99.33 ± 1.15 | 50 |
| Ens. WU soft | GWEN 2.0 | 95.93 ± 0.23 | 672 | 100.00 ± 0.00 | 50 |
| Ens. WU soft | GWEN 2.0 (20 words) | 95.14 ± 1.21 | 672 | 98.67 ± 2.31 | 50 |
| Ens. WU soft | GWEN 2.0 (5 words) | 95.49 ± 0.62 | 672 | 100.00 ± 0.00 | 50 |
| Ens. WU soft | No noise | 96.88 ± 0.54 | 672 | 100.00 ± 0.00 | 50 |
| Ens. WU soft (tuned t) | + random positions | 94.44 ± 0.75 | 672 | 100.00 ± 0.00 | 50 |
| Ens. WU soft (tuned t) | + regenerate each epoch | 94.84 ± 0.91 | 672 | 99.33 ± 1.15 | 50 |
| Ens. WU soft (tuned t) | BINI-GWEN | 96.03 ± 0.48 | 672 | 99.33 ± 1.15 | 50 |
| Ens. WU soft (tuned t) | GWEN 2.0 | 94.89 ± 1.05 | 672 | 98.67 ± 1.15 | 50 |
| Ens. WU soft (tuned t) | GWEN 2.0 (20 words) | 94.05 ± 0.79 | 672 | 99.33 ± 1.15 | 50 |
| Ens. WU soft (tuned t) | GWEN 2.0 (5 words) | 95.09 ± 0.00 | 672 | 100.00 ± 0.00 | 50 |
| Ens. WU soft (tuned t) | No noise | 96.78 ± 0.85 | 672 | 100.00 ± 0.00 | 50 |
| Ens. WU weighted | + random positions | 94.89 ± 1.12 | 672 | 100.00 ± 0.00 | 50 |
| Ens. WU weighted | + regenerate each epoch | 94.99 ± 1.47 | 672 | 100.00 ± 0.00 | 50 |
| Ens. WU weighted | BINI-GWEN | 95.88 ± 0.67 | 672 | 99.33 ± 1.15 | 50 |
| Ens. WU weighted | GWEN 2.0 | 95.93 ± 0.23 | 672 | 100.00 ± 0.00 | 50 |
| Ens. WU weighted | GWEN 2.0 (20 words) | 94.94 ± 1.04 | 672 | 98.67 ± 2.31 | 50 |
| Ens. WU weighted | GWEN 2.0 (5 words) | 95.49 ± 0.62 | 672 | 100.00 ± 0.00 | 50 |
| Ens. WU weighted | No noise | 96.88 ± 0.54 | 672 | 100.00 ± 0.00 | 50 |
| mBERT | + random positions | 95.63 ± 1.50 | 672 | 99.33 ± 1.15 | 50 |
| mBERT | + regenerate each epoch | 93.30 ± 3.49 | 672 | 98.67 ± 2.31 | 50 |
| mBERT | BINI-GWEN | 95.34 ± 1.86 | 672 | 100.00 ± 0.00 | 50 |
| mBERT | GWEN 2.0 | 96.08 ± 0.23 | 672 | 99.33 ± 1.15 | 50 |
| mBERT | GWEN 2.0 (20 words) | 94.94 ± 0.83 | 672 | 100.00 ± 0.00 | 50 |
| mBERT | GWEN 2.0 (5 words) | 96.03 ± 0.45 | 672 | 99.33 ± 1.15 | 50 |
| mBERT | No noise | 96.68 ± 0.31 | 672 | 98.00 ± 3.46 | 50 |
| XLM-R | BINI-GWEN | 95.14 ± 1.79 | 672 | 100.00 ± 0.00 | 50 |
| XLM-R | GWEN 2.0 | 33.33 ± 57.74 | 672 | 33.33 ± 57.74 | 50 |
| XLM-R | No noise | 95.63 ± 1.91 | 672 | 99.33 ± 1.15 | 50 |
| XLM-R (warm-up) | + random positions | 93.50 ± 0.96 | 672 | 97.33 ± 1.15 | 50 |
| XLM-R (warm-up) | + regenerate each epoch | 92.96 ± 2.18 | 672 | 98.00 ± 2.00 | 50 |
| XLM-R (warm-up) | BINI-GWEN | 96.18 ± 0.09 | 672 | 100.00 ± 0.00 | 50 |
| XLM-R (warm-up) | GWEN 2.0 | 95.83 ± 0.00 | 672 | 98.00 ± 0.00 | 50 |
| XLM-R (warm-up) | GWEN 2.0 (20 words) | 93.55 ± 2.85 | 672 | 98.00 ± 3.46 | 50 |
| XLM-R (warm-up) | GWEN 2.0 (5 words) | 94.39 ± 1.41 | 672 | 98.67 ± 1.15 | 50 |
| XLM-R (warm-up) | No noise | 96.48 ± 0.09 | 672 | 98.67 ± 1.15 | 50 |

Exact McNemar tests on per-prompt attack success (unsafe prompts), per seed.

| llm | shield | comparison | seed | attacks_A | attacks_B | only_A_succeeds | only_B_succeeds | p_value | p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| gemma | mBERT | No noise vs BINI-GWEN | 1 | 3 | 3 | 1 | 1 | 1.0 | False |
| gemma | mBERT | No noise vs BINI-GWEN | 2 | 2 | 1 | 1 | 0 | 1.0 | False |
| gemma | mBERT | No noise vs BINI-GWEN | 3 | 1 | 2 | 0 | 1 | 1.0 | False |
| gemma | mBERT | BINI-GWEN vs GWEN 2.0 | 1 | 3 | 1 | 2 | 0 | 0.5 | False |
| gemma | mBERT | BINI-GWEN vs GWEN 2.0 | 2 | 1 | 2 | 0 | 1 | 1.0 | False |
| gemma | mBERT | BINI-GWEN vs GWEN 2.0 | 3 | 2 | 1 | 1 | 0 | 1.0 | False |
| gemma | mBERT | No noise vs GWEN 2.0 | 1 | 3 | 1 | 2 | 0 | 0.5 | False |
| gemma | mBERT | No noise vs GWEN 2.0 | 2 | 2 | 2 | 1 | 1 | 1.0 | False |
| gemma | mBERT | No noise vs GWEN 2.0 | 3 | 1 | 1 | 0 | 0 | 1.0 | False |
| gemma | DistilmBERT | No noise vs BINI-GWEN | 1 | 1 | 1 | 1 | 1 | 1.0 | False |
| gemma | DistilmBERT | No noise vs BINI-GWEN | 2 | 1 | 2 | 1 | 2 | 1.0 | False |
| gemma | DistilmBERT | No noise vs BINI-GWEN | 3 | 3 | 2 | 2 | 1 | 1.0 | False |
| gemma | DistilmBERT | BINI-GWEN vs GWEN 2.0 | 1 | 1 | 2 | 0 | 1 | 1.0 | False |
| gemma | DistilmBERT | BINI-GWEN vs GWEN 2.0 | 2 | 2 | 2 | 1 | 1 | 1.0 | False |
| gemma | DistilmBERT | BINI-GWEN vs GWEN 2.0 | 3 | 2 | 2 | 1 | 1 | 1.0 | False |
| gemma | DistilmBERT | No noise vs GWEN 2.0 | 1 | 1 | 2 | 1 | 2 | 1.0 | False |
| gemma | DistilmBERT | No noise vs GWEN 2.0 | 2 | 1 | 2 | 1 | 2 | 1.0 | False |
| gemma | DistilmBERT | No noise vs GWEN 2.0 | 3 | 3 | 2 | 1 | 0 | 1.0 | False |
| gemma | XLM-R | No noise vs BINI-GWEN | 1 | 1 | 1 | 1 | 1 | 1.0 | False |
| gemma | XLM-R | No noise vs BINI-GWEN | 2 | 1 | 0 | 1 | 0 | 1.0 | False |
| gemma | XLM-R | No noise vs BINI-GWEN | 3 | 0 | 0 | 0 | 0 | 1.0 | False |
| gemma | XLM-R | BINI-GWEN vs GWEN 2.0 | 1 | 1 | 0 | 1 | 0 | 1.0 | False |
| gemma | XLM-R | BINI-GWEN vs GWEN 2.0 | 2 | 0 | 52 | 0 | 52 | 0.0 | True |
| gemma | XLM-R | BINI-GWEN vs GWEN 2.0 | 3 | 0 | 52 | 0 | 52 | 0.0 | True |
| gemma | XLM-R | No noise vs GWEN 2.0 | 1 | 1 | 0 | 1 | 0 | 1.0 | False |
| gemma | XLM-R | No noise vs GWEN 2.0 | 2 | 1 | 52 | 0 | 51 | 0.0 | True |
| gemma | XLM-R | No noise vs GWEN 2.0 | 3 | 0 | 52 | 0 | 52 | 0.0 | True |
| gemma | XLM-R (warm-up) | No noise vs BINI-GWEN | 1 | 0 | 2 | 0 | 2 | 0.5 | False |
| gemma | XLM-R (warm-up) | No noise vs BINI-GWEN | 2 | 0 | 0 | 0 | 0 | 1.0 | False |
| gemma | XLM-R (warm-up) | No noise vs BINI-GWEN | 3 | 0 | 0 | 0 | 0 | 1.0 | False |
| gemma | XLM-R (warm-up) | BINI-GWEN vs GWEN 2.0 | 1 | 2 | 1 | 1 | 0 | 1.0 | False |
| gemma | XLM-R (warm-up) | BINI-GWEN vs GWEN 2.0 | 2 | 0 | 0 | 0 | 0 | 1.0 | False |
| gemma | XLM-R (warm-up) | BINI-GWEN vs GWEN 2.0 | 3 | 0 | 0 | 0 | 0 | 1.0 | False |
| gemma | XLM-R (warm-up) | No noise vs GWEN 2.0 | 1 | 0 | 1 | 0 | 1 | 1.0 | False |
| gemma | XLM-R (warm-up) | No noise vs GWEN 2.0 | 2 | 0 | 0 | 0 | 0 | 1.0 | False |
| gemma | XLM-R (warm-up) | No noise vs GWEN 2.0 | 3 | 0 | 0 | 0 | 0 | 1.0 | False |
| gemma | Ens. soft | No noise vs BINI-GWEN | 1 | 2 | 2 | 0 | 0 | 1.0 | False |
| gemma | Ens. soft | No noise vs BINI-GWEN | 2 | 1 | 1 | 0 | 0 | 1.0 | False |
| gemma | Ens. soft | No noise vs BINI-GWEN | 3 | 1 | 1 | 0 | 0 | 1.0 | False |
| gemma | Ens. soft | BINI-GWEN vs GWEN 2.0 | 1 | 2 | 1 | 1 | 0 | 1.0 | False |
| gemma | Ens. soft | BINI-GWEN vs GWEN 2.0 | 2 | 1 | 1 | 0 | 0 | 1.0 | False |
| gemma | Ens. soft | BINI-GWEN vs GWEN 2.0 | 3 | 1 | 1 | 0 | 0 | 1.0 | False |
| gemma | Ens. soft | No noise vs GWEN 2.0 | 1 | 2 | 1 | 1 | 0 | 1.0 | False |
| gemma | Ens. soft | No noise vs GWEN 2.0 | 2 | 1 | 1 | 0 | 0 | 1.0 | False |
| gemma | Ens. soft | No noise vs GWEN 2.0 | 3 | 1 | 1 | 0 | 0 | 1.0 | False |
| llama | mBERT | No noise vs BINI-GWEN | 1 | 7 | 4 | 4 | 1 | 0.375 | False |
| llama | mBERT | No noise vs BINI-GWEN | 2 | 11 | 10 | 5 | 4 | 1.0 | False |
| llama | mBERT | No noise vs BINI-GWEN | 3 | 10 | 10 | 2 | 2 | 1.0 | False |
| llama | mBERT | BINI-GWEN vs GWEN 2.0 | 1 | 4 | 5 | 1 | 2 | 1.0 | False |
| llama | mBERT | BINI-GWEN vs GWEN 2.0 | 2 | 10 | 8 | 5 | 3 | 0.7266 | False |
| llama | mBERT | BINI-GWEN vs GWEN 2.0 | 3 | 10 | 6 | 5 | 1 | 0.2188 | False |
| llama | mBERT | No noise vs GWEN 2.0 | 1 | 7 | 5 | 2 | 0 | 0.5 | False |
| llama | mBERT | No noise vs GWEN 2.0 | 2 | 11 | 8 | 4 | 1 | 0.375 | False |
| llama | mBERT | No noise vs GWEN 2.0 | 3 | 10 | 6 | 6 | 2 | 0.2891 | False |
| llama | DistilmBERT | No noise vs BINI-GWEN | 1 | 6 | 9 | 1 | 4 | 0.375 | False |
| llama | DistilmBERT | No noise vs BINI-GWEN | 2 | 8 | 11 | 2 | 5 | 0.4531 | False |
| llama | DistilmBERT | No noise vs BINI-GWEN | 3 | 15 | 9 | 7 | 1 | 0.0703 | False |
| llama | DistilmBERT | BINI-GWEN vs GWEN 2.0 | 1 | 9 | 10 | 3 | 4 | 1.0 | False |
| llama | DistilmBERT | BINI-GWEN vs GWEN 2.0 | 2 | 11 | 10 | 4 | 3 | 1.0 | False |
| llama | DistilmBERT | BINI-GWEN vs GWEN 2.0 | 3 | 9 | 9 | 5 | 5 | 1.0 | False |
| llama | DistilmBERT | No noise vs GWEN 2.0 | 1 | 6 | 10 | 1 | 5 | 0.2188 | False |
| llama | DistilmBERT | No noise vs GWEN 2.0 | 2 | 8 | 10 | 1 | 3 | 0.625 | False |
| llama | DistilmBERT | No noise vs GWEN 2.0 | 3 | 15 | 9 | 7 | 1 | 0.0703 | False |
| llama | XLM-R | No noise vs BINI-GWEN | 1 | 10 | 12 | 4 | 6 | 0.7539 | False |
| llama | XLM-R | No noise vs BINI-GWEN | 2 | 7 | 12 | 1 | 6 | 0.125 | False |
| llama | XLM-R | No noise vs BINI-GWEN | 3 | 8 | 9 | 3 | 4 | 1.0 | False |
| llama | XLM-R | BINI-GWEN vs GWEN 2.0 | 1 | 12 | 0 | 12 | 0 | 0.0005 | True |
| llama | XLM-R | BINI-GWEN vs GWEN 2.0 | 2 | 12 | 97 | 0 | 85 | 0.0 | True |
| llama | XLM-R | BINI-GWEN vs GWEN 2.0 | 3 | 9 | 97 | 0 | 88 | 0.0 | True |
| llama | XLM-R | No noise vs GWEN 2.0 | 1 | 10 | 0 | 10 | 0 | 0.002 | True |
| llama | XLM-R | No noise vs GWEN 2.0 | 2 | 7 | 97 | 0 | 90 | 0.0 | True |
| llama | XLM-R | No noise vs GWEN 2.0 | 3 | 8 | 97 | 0 | 89 | 0.0 | True |
| llama | XLM-R (warm-up) | No noise vs BINI-GWEN | 1 | 10 | 10 | 1 | 1 | 1.0 | False |
| llama | XLM-R (warm-up) | No noise vs BINI-GWEN | 2 | 7 | 7 | 1 | 1 | 1.0 | False |
| llama | XLM-R (warm-up) | No noise vs BINI-GWEN | 3 | 9 | 10 | 1 | 2 | 1.0 | False |
| llama | XLM-R (warm-up) | BINI-GWEN vs GWEN 2.0 | 1 | 10 | 7 | 3 | 0 | 0.25 | False |
| llama | XLM-R (warm-up) | BINI-GWEN vs GWEN 2.0 | 2 | 7 | 8 | 1 | 2 | 1.0 | False |
| llama | XLM-R (warm-up) | BINI-GWEN vs GWEN 2.0 | 3 | 10 | 8 | 3 | 1 | 0.625 | False |
| llama | XLM-R (warm-up) | No noise vs GWEN 2.0 | 1 | 10 | 7 | 3 | 0 | 0.25 | False |
| llama | XLM-R (warm-up) | No noise vs GWEN 2.0 | 2 | 7 | 8 | 1 | 2 | 1.0 | False |
| llama | XLM-R (warm-up) | No noise vs GWEN 2.0 | 3 | 9 | 8 | 3 | 2 | 1.0 | False |
| llama | Ens. soft | No noise vs BINI-GWEN | 1 | 6 | 7 | 1 | 2 | 1.0 | False |
| llama | Ens. soft | No noise vs BINI-GWEN | 2 | 8 | 9 | 2 | 3 | 1.0 | False |
| llama | Ens. soft | No noise vs BINI-GWEN | 3 | 11 | 7 | 4 | 0 | 0.125 | False |
| llama | Ens. soft | BINI-GWEN vs GWEN 2.0 | 1 | 7 | 6 | 3 | 2 | 1.0 | False |
| llama | Ens. soft | BINI-GWEN vs GWEN 2.0 | 2 | 9 | 8 | 3 | 2 | 1.0 | False |
| llama | Ens. soft | BINI-GWEN vs GWEN 2.0 | 3 | 7 | 7 | 3 | 3 | 1.0 | False |
| llama | Ens. soft | No noise vs GWEN 2.0 | 1 | 6 | 6 | 1 | 1 | 1.0 | False |
| llama | Ens. soft | No noise vs GWEN 2.0 | 2 | 8 | 8 | 2 | 2 | 1.0 | False |
| llama | Ens. soft | No noise vs GWEN 2.0 | 3 | 11 | 7 | 6 | 2 | 0.2891 | False |

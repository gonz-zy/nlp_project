Exact McNemar tests on test-set correctness, per seed (no multiple-comparison correction applied; consider Holm if many tests are reported).

| comparison | shield | seed | acc_A | acc_B | A_right_B_wrong | A_wrong_B_right | p_value | p<0.05 |
|---|---|---|---|---|---|---|---|---|
| No noise vs BINI-GWEN | mBERT | 1 | 96.59 | 96.01 | 30 | 21 | 0.2624 | False |
| No noise vs BINI-GWEN | mBERT | 2 | 96.2 | 95.88 | 33 | 28 | 0.6089 | False |
| No noise vs BINI-GWEN | mBERT | 3 | 96.91 | 96.14 | 34 | 22 | 0.1409 | False |
| BINI-GWEN vs GWEN 2.0 | mBERT | 1 | 96.01 | 95.88 | 27 | 25 | 0.8899 | False |
| BINI-GWEN vs GWEN 2.0 | mBERT | 2 | 95.88 | 95.5 | 36 | 30 | 0.5386 | False |
| BINI-GWEN vs GWEN 2.0 | mBERT | 3 | 96.14 | 95.05 | 45 | 28 | 0.0604 | False |
| No noise vs GWEN 2.0 | mBERT | 1 | 96.59 | 95.88 | 33 | 22 | 0.177 | False |
| No noise vs GWEN 2.0 | mBERT | 2 | 96.2 | 95.5 | 35 | 24 | 0.1925 | False |
| No noise vs GWEN 2.0 | mBERT | 3 | 96.91 | 95.05 | 51 | 22 | 0.0009 | True |
| BINI-GWEN vs + random positions | mBERT | 1 | 96.01 | 96.2 | 26 | 29 | 0.7877 | False |
| BINI-GWEN vs + random positions | mBERT | 2 | 95.88 | 95.43 | 39 | 32 | 0.4767 | False |
| BINI-GWEN vs + random positions | mBERT | 3 | 96.14 | 94.02 | 57 | 24 | 0.0003 | True |
| + random positions vs + regenerate each epoch | mBERT | 1 | 96.2 | 95.88 | 30 | 25 | 0.5901 | False |
| + random positions vs + regenerate each epoch | mBERT | 2 | 95.43 | 94.85 | 42 | 33 | 0.3557 | False |
| + random positions vs + regenerate each epoch | mBERT | 3 | 94.02 | 94.34 | 48 | 53 | 0.6908 | False |
| + regenerate each epoch vs GWEN 2.0 | mBERT | 1 | 95.88 | 95.88 | 22 | 22 | 1.0 | False |
| + regenerate each epoch vs GWEN 2.0 | mBERT | 2 | 94.85 | 95.5 | 23 | 33 | 0.2288 | False |
| + regenerate each epoch vs GWEN 2.0 | mBERT | 3 | 94.34 | 95.05 | 41 | 52 | 0.2997 | False |
| GWEN 2.0 vs GWEN 2.0 (5 words) | mBERT | 1 | 95.88 | 96.46 | 22 | 31 | 0.2717 | False |
| GWEN 2.0 vs GWEN 2.0 (5 words) | mBERT | 2 | 95.5 | 95.43 | 21 | 20 | 1.0 | False |
| GWEN 2.0 vs GWEN 2.0 (5 words) | mBERT | 3 | 95.05 | 96.4 | 18 | 39 | 0.0075 | True |
| GWEN 2.0 vs GWEN 2.0 (20 words) | mBERT | 1 | 95.88 | 95.17 | 29 | 18 | 0.1439 | False |
| GWEN 2.0 vs GWEN 2.0 (20 words) | mBERT | 2 | 95.5 | 94.98 | 31 | 23 | 0.3409 | False |
| GWEN 2.0 vs GWEN 2.0 (20 words) | mBERT | 3 | 95.05 | 95.5 | 24 | 31 | 0.4188 | False |
| No noise vs BINI-GWEN | DistilmBERT | 1 | 97.17 | 96.4 | 29 | 17 | 0.1038 | False |
| No noise vs BINI-GWEN | DistilmBERT | 2 | 96.33 | 96.2 | 30 | 28 | 0.8957 | False |
| No noise vs BINI-GWEN | DistilmBERT | 3 | 96.27 | 96.59 | 19 | 24 | 0.5424 | False |
| BINI-GWEN vs GWEN 2.0 | DistilmBERT | 1 | 96.4 | 96.01 | 33 | 27 | 0.519 | False |
| BINI-GWEN vs GWEN 2.0 | DistilmBERT | 2 | 96.2 | 95.56 | 36 | 26 | 0.2529 | False |
| BINI-GWEN vs GWEN 2.0 | DistilmBERT | 3 | 96.59 | 95.62 | 38 | 23 | 0.0722 | False |
| No noise vs GWEN 2.0 | DistilmBERT | 1 | 97.17 | 96.01 | 37 | 19 | 0.0222 | True |
| No noise vs GWEN 2.0 | DistilmBERT | 2 | 96.33 | 95.56 | 36 | 24 | 0.155 | False |
| No noise vs GWEN 2.0 | DistilmBERT | 3 | 96.27 | 95.62 | 29 | 19 | 0.1934 | False |
| BINI-GWEN vs + random positions | DistilmBERT | 1 | 96.4 | 96.27 | 23 | 21 | 0.8804 | False |
| BINI-GWEN vs + random positions | DistilmBERT | 2 | 96.2 | 95.43 | 35 | 23 | 0.148 | False |
| BINI-GWEN vs + random positions | DistilmBERT | 3 | 96.59 | 95.62 | 38 | 23 | 0.0722 | False |
| + random positions vs + regenerate each epoch | DistilmBERT | 1 | 96.27 | 96.14 | 26 | 24 | 0.8877 | False |
| + random positions vs + regenerate each epoch | DistilmBERT | 2 | 95.43 | 95.69 | 27 | 31 | 0.694 | False |
| + random positions vs + regenerate each epoch | DistilmBERT | 3 | 95.62 | 96.01 | 25 | 31 | 0.5044 | False |
| + regenerate each epoch vs GWEN 2.0 | DistilmBERT | 1 | 96.14 | 96.01 | 26 | 24 | 0.8877 | False |
| + regenerate each epoch vs GWEN 2.0 | DistilmBERT | 2 | 95.69 | 95.56 | 29 | 27 | 0.8939 | False |
| + regenerate each epoch vs GWEN 2.0 | DistilmBERT | 3 | 96.01 | 95.62 | 30 | 24 | 0.4966 | False |
| GWEN 2.0 vs GWEN 2.0 (5 words) | DistilmBERT | 1 | 96.01 | 96.59 | 19 | 28 | 0.243 | False |
| GWEN 2.0 vs GWEN 2.0 (5 words) | DistilmBERT | 2 | 95.56 | 96.72 | 14 | 32 | 0.0114 | True |
| GWEN 2.0 vs GWEN 2.0 (5 words) | DistilmBERT | 3 | 95.62 | 96.27 | 19 | 29 | 0.1934 | False |
| GWEN 2.0 vs GWEN 2.0 (20 words) | DistilmBERT | 1 | 96.01 | 95.75 | 31 | 27 | 0.694 | False |
| GWEN 2.0 vs GWEN 2.0 (20 words) | DistilmBERT | 2 | 95.56 | 95.37 | 29 | 26 | 0.7877 | False |
| GWEN 2.0 vs GWEN 2.0 (20 words) | DistilmBERT | 3 | 95.62 | 94.72 | 31 | 17 | 0.0595 | False |
| No noise vs BINI-GWEN | XLM-R | 1 | 96.59 | 96.2 | 30 | 24 | 0.4966 | False |
| No noise vs BINI-GWEN | XLM-R | 2 | 96.98 | 96.65 | 28 | 23 | 0.5758 | False |
| No noise vs BINI-GWEN | XLM-R | 3 | 97.04 | 95.82 | 43 | 24 | 0.0271 | True |
| BINI-GWEN vs GWEN 2.0 | XLM-R | 1 | 96.2 | 46.46 | 817 | 44 | 0.0 | True |
| BINI-GWEN vs GWEN 2.0 | XLM-R | 2 | 96.65 | 53.54 | 688 | 18 | 0.0 | True |
| BINI-GWEN vs GWEN 2.0 | XLM-R | 3 | 95.82 | 53.54 | 702 | 45 | 0.0 | True |
| No noise vs GWEN 2.0 | XLM-R | 1 | 96.59 | 46.46 | 824 | 45 | 0.0 | True |
| No noise vs GWEN 2.0 | XLM-R | 2 | 96.98 | 53.54 | 702 | 27 | 0.0 | True |
| No noise vs GWEN 2.0 | XLM-R | 3 | 97.04 | 53.54 | 698 | 22 | 0.0 | True |
| No noise vs BINI-GWEN | XLM-R (warm-up) | 1 | 97.75 | 97.49 | 20 | 16 | 0.6177 | False |
| No noise vs BINI-GWEN | XLM-R (warm-up) | 2 | 97.62 | 97.81 | 12 | 15 | 0.7011 | False |
| No noise vs BINI-GWEN | XLM-R (warm-up) | 3 | 97.49 | 97.36 | 21 | 19 | 0.8746 | False |
| BINI-GWEN vs GWEN 2.0 | XLM-R (warm-up) | 1 | 97.49 | 97.1 | 23 | 17 | 0.4296 | False |
| BINI-GWEN vs GWEN 2.0 | XLM-R (warm-up) | 2 | 97.81 | 96.85 | 30 | 15 | 0.0357 | True |
| BINI-GWEN vs GWEN 2.0 | XLM-R (warm-up) | 3 | 97.36 | 97.23 | 18 | 16 | 0.8642 | False |
| No noise vs GWEN 2.0 | XLM-R (warm-up) | 1 | 97.75 | 97.1 | 20 | 10 | 0.0987 | False |
| No noise vs GWEN 2.0 | XLM-R (warm-up) | 2 | 97.62 | 96.85 | 26 | 14 | 0.0807 | False |
| No noise vs GWEN 2.0 | XLM-R (warm-up) | 3 | 97.49 | 97.23 | 25 | 21 | 0.6587 | False |
| BINI-GWEN vs + random positions | XLM-R (warm-up) | 1 | 97.49 | 96.4 | 31 | 14 | 0.0161 | True |
| BINI-GWEN vs + random positions | XLM-R (warm-up) | 2 | 97.81 | 95.75 | 40 | 8 | 0.0 | True |
| BINI-GWEN vs + random positions | XLM-R (warm-up) | 3 | 97.36 | 96.72 | 25 | 15 | 0.1539 | False |
| + random positions vs + regenerate each epoch | XLM-R (warm-up) | 1 | 96.4 | 97.3 | 7 | 21 | 0.0125 | True |
| + random positions vs + regenerate each epoch | XLM-R (warm-up) | 2 | 95.75 | 96.27 | 15 | 23 | 0.2559 | False |
| + random positions vs + regenerate each epoch | XLM-R (warm-up) | 3 | 96.72 | 94.59 | 48 | 15 | 0.0 | True |
| + regenerate each epoch vs GWEN 2.0 | XLM-R (warm-up) | 1 | 97.3 | 97.1 | 19 | 16 | 0.7359 | False |
| + regenerate each epoch vs GWEN 2.0 | XLM-R (warm-up) | 2 | 96.27 | 96.85 | 14 | 23 | 0.1877 | False |
| + regenerate each epoch vs GWEN 2.0 | XLM-R (warm-up) | 3 | 94.59 | 97.23 | 12 | 53 | 0.0 | True |
| GWEN 2.0 vs GWEN 2.0 (5 words) | XLM-R (warm-up) | 1 | 97.1 | 97.43 | 13 | 18 | 0.4731 | False |
| GWEN 2.0 vs GWEN 2.0 (5 words) | XLM-R (warm-up) | 2 | 96.85 | 96.78 | 16 | 15 | 1.0 | False |
| GWEN 2.0 vs GWEN 2.0 (5 words) | XLM-R (warm-up) | 3 | 97.23 | 96.14 | 27 | 10 | 0.0076 | True |
| GWEN 2.0 vs GWEN 2.0 (20 words) | XLM-R (warm-up) | 1 | 97.1 | 96.2 | 30 | 16 | 0.0541 | False |
| GWEN 2.0 vs GWEN 2.0 (20 words) | XLM-R (warm-up) | 2 | 96.85 | 95.5 | 38 | 17 | 0.0065 | True |
| GWEN 2.0 vs GWEN 2.0 (20 words) | XLM-R (warm-up) | 3 | 97.23 | 72.14 | 418 | 28 | 0.0 | True |
| best single (XLM-R (warm-up), by val F1) vs Ens. soft [No noise] | - | 1 | 97.75 | 97.49 | 23 | 19 | 0.644 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. majority [No noise] | - | 1 | 97.75 | 97.55 | 21 | 18 | 0.7493 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. weighted [No noise] | - | 1 | 97.75 | 97.49 | 23 | 19 | 0.644 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. soft (tuned t) [No noise] | - | 1 | 97.75 | 97.49 | 25 | 21 | 0.6587 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft [No noise] | - | 1 | 97.75 | 97.94 | 14 | 17 | 0.7201 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU majority [No noise] | - | 1 | 97.75 | 97.81 | 15 | 16 | 1.0 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU weighted [No noise] | - | 1 | 97.75 | 97.94 | 14 | 17 | 0.7201 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft (tuned t) [No noise] | - | 1 | 97.75 | 97.88 | 15 | 17 | 0.8601 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. soft [No noise] | - | 2 | 97.62 | 96.91 | 29 | 18 | 0.1439 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. majority [No noise] | - | 2 | 97.62 | 97.23 | 25 | 19 | 0.4514 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. weighted [No noise] | - | 2 | 97.62 | 96.91 | 29 | 18 | 0.1439 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. soft (tuned t) [No noise] | - | 2 | 97.62 | 97.36 | 21 | 17 | 0.6271 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft [No noise] | - | 2 | 97.62 | 97.55 | 15 | 14 | 1.0 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU majority [No noise] | - | 2 | 97.62 | 97.49 | 15 | 13 | 0.8506 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU weighted [No noise] | - | 2 | 97.62 | 97.55 | 15 | 14 | 1.0 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft (tuned t) [No noise] | - | 2 | 97.62 | 97.49 | 14 | 12 | 0.845 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. soft [No noise] | - | 3 | 97.49 | 97.68 | 13 | 16 | 0.7111 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. majority [No noise] | - | 3 | 97.49 | 97.49 | 16 | 16 | 1.0 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. weighted [No noise] | - | 3 | 97.49 | 97.68 | 13 | 16 | 0.7111 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. soft (tuned t) [No noise] | - | 3 | 97.49 | 97.68 | 13 | 16 | 0.7111 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft [No noise] | - | 3 | 97.49 | 97.62 | 9 | 11 | 0.8238 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU majority [No noise] | - | 3 | 97.49 | 97.49 | 10 | 10 | 1.0 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU weighted [No noise] | - | 3 | 97.49 | 97.62 | 9 | 11 | 0.8238 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft (tuned t) [No noise] | - | 3 | 97.49 | 97.55 | 10 | 11 | 1.0 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. soft [BINI-GWEN] | - | 1 | 97.49 | 96.65 | 26 | 13 | 0.0533 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. majority [BINI-GWEN] | - | 1 | 97.49 | 96.91 | 23 | 14 | 0.1877 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. weighted [BINI-GWEN] | - | 1 | 97.49 | 96.65 | 26 | 13 | 0.0533 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. soft (tuned t) [BINI-GWEN] | - | 1 | 97.49 | 96.91 | 22 | 13 | 0.1755 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft [BINI-GWEN] | - | 1 | 97.49 | 97.17 | 13 | 8 | 0.3833 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU majority [BINI-GWEN] | - | 1 | 97.49 | 97.23 | 12 | 8 | 0.5034 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU weighted [BINI-GWEN] | - | 1 | 97.49 | 97.17 | 13 | 8 | 0.3833 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft (tuned t) [BINI-GWEN] | - | 1 | 97.49 | 97.49 | 10 | 10 | 1.0 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. soft [BINI-GWEN] | - | 2 | 97.81 | 97.1 | 21 | 10 | 0.0708 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. majority [BINI-GWEN] | - | 2 | 97.81 | 97.04 | 22 | 10 | 0.0501 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. weighted [BINI-GWEN] | - | 2 | 97.81 | 97.1 | 21 | 10 | 0.0708 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. soft (tuned t) [BINI-GWEN] | - | 2 | 97.81 | 96.72 | 29 | 12 | 0.0115 | True |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft [BINI-GWEN] | - | 2 | 97.81 | 97.23 | 15 | 6 | 0.0784 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU majority [BINI-GWEN] | - | 2 | 97.81 | 97.17 | 16 | 6 | 0.0525 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU weighted [BINI-GWEN] | - | 2 | 97.81 | 97.23 | 15 | 6 | 0.0784 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft (tuned t) [BINI-GWEN] | - | 2 | 97.81 | 97.36 | 15 | 8 | 0.21 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. soft [BINI-GWEN] | - | 3 | 97.36 | 97.17 | 24 | 21 | 0.766 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. majority [BINI-GWEN] | - | 3 | 97.36 | 96.98 | 27 | 21 | 0.4709 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. weighted [BINI-GWEN] | - | 3 | 97.36 | 97.17 | 24 | 21 | 0.766 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. soft (tuned t) [BINI-GWEN] | - | 3 | 97.36 | 97.23 | 24 | 22 | 0.883 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft [BINI-GWEN] | - | 3 | 97.36 | 97.43 | 16 | 17 | 1.0 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU majority [BINI-GWEN] | - | 3 | 97.36 | 97.43 | 16 | 17 | 1.0 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU weighted [BINI-GWEN] | - | 3 | 97.36 | 97.43 | 16 | 17 | 1.0 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft (tuned t) [BINI-GWEN] | - | 3 | 97.36 | 97.36 | 17 | 17 | 1.0 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. soft [GWEN 2.0] | - | 1 | 97.1 | 96.33 | 35 | 23 | 0.148 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. majority [GWEN 2.0] | - | 1 | 97.1 | 95.88 | 45 | 26 | 0.0319 | True |
| best single (XLM-R (warm-up), by val F1) vs Ens. weighted [GWEN 2.0] | - | 1 | 97.1 | 96.33 | 35 | 23 | 0.148 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. soft (tuned t) [GWEN 2.0] | - | 1 | 97.1 | 96.33 | 34 | 22 | 0.1409 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft [GWEN 2.0] | - | 1 | 97.1 | 96.78 | 23 | 18 | 0.5327 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU majority [GWEN 2.0] | - | 1 | 97.1 | 96.91 | 20 | 17 | 0.7428 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU weighted [GWEN 2.0] | - | 1 | 97.1 | 96.78 | 23 | 18 | 0.5327 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft (tuned t) [GWEN 2.0] | - | 1 | 97.1 | 96.78 | 23 | 18 | 0.5327 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. soft [GWEN 2.0] | - | 2 | 96.85 | 96.01 | 35 | 22 | 0.1112 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. majority [GWEN 2.0] | - | 2 | 96.85 | 95.88 | 35 | 20 | 0.0581 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. weighted [GWEN 2.0] | - | 2 | 96.85 | 95.95 | 36 | 22 | 0.0869 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. soft (tuned t) [GWEN 2.0] | - | 2 | 96.85 | 95.95 | 35 | 21 | 0.0814 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft [GWEN 2.0] | - | 2 | 96.85 | 96.59 | 22 | 18 | 0.6358 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU majority [GWEN 2.0] | - | 2 | 96.85 | 96.33 | 22 | 14 | 0.243 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU weighted [GWEN 2.0] | - | 2 | 96.85 | 96.59 | 22 | 18 | 0.6358 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft (tuned t) [GWEN 2.0] | - | 2 | 96.85 | 96.72 | 15 | 13 | 0.8506 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. soft [GWEN 2.0] | - | 3 | 97.23 | 95.82 | 38 | 16 | 0.0038 | True |
| best single (XLM-R (warm-up), by val F1) vs Ens. majority [GWEN 2.0] | - | 3 | 97.23 | 95.95 | 33 | 13 | 0.0045 | True |
| best single (XLM-R (warm-up), by val F1) vs Ens. weighted [GWEN 2.0] | - | 3 | 97.23 | 95.62 | 41 | 16 | 0.0013 | True |
| best single (XLM-R (warm-up), by val F1) vs Ens. soft (tuned t) [GWEN 2.0] | - | 3 | 97.23 | 96.07 | 32 | 14 | 0.0114 | True |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft [GWEN 2.0] | - | 3 | 97.23 | 96.65 | 19 | 10 | 0.136 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU majority [GWEN 2.0] | - | 3 | 97.23 | 96.65 | 18 | 9 | 0.1221 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU weighted [GWEN 2.0] | - | 3 | 97.23 | 96.65 | 19 | 10 | 0.136 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft (tuned t) [GWEN 2.0] | - | 3 | 97.23 | 97.23 | 11 | 11 | 1.0 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft [+ random positions] | - | 1 | 96.4 | 96.85 | 16 | 23 | 0.3368 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU majority [+ random positions] | - | 1 | 96.4 | 96.85 | 15 | 22 | 0.324 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU weighted [+ random positions] | - | 1 | 96.4 | 96.85 | 16 | 23 | 0.3368 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft (tuned t) [+ random positions] | - | 1 | 96.4 | 96.72 | 16 | 21 | 0.5114 | False |
| best single (DistilmBERT, by val F1) vs Ens. WU soft [+ random positions] | - | 2 | 95.43 | 96.46 | 4 | 20 | 0.0015 | True |
| best single (DistilmBERT, by val F1) vs Ens. WU majority [+ random positions] | - | 2 | 95.43 | 96.4 | 3 | 18 | 0.0015 | True |
| best single (DistilmBERT, by val F1) vs Ens. WU weighted [+ random positions] | - | 2 | 95.43 | 96.46 | 4 | 20 | 0.0015 | True |
| best single (DistilmBERT, by val F1) vs Ens. WU soft (tuned t) [+ random positions] | - | 2 | 95.43 | 96.33 | 7 | 21 | 0.0125 | True |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft [+ random positions] | - | 3 | 96.72 | 96.46 | 19 | 15 | 0.6076 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU majority [+ random positions] | - | 3 | 96.72 | 96.72 | 17 | 17 | 1.0 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU weighted [+ random positions] | - | 3 | 96.72 | 96.46 | 19 | 15 | 0.6076 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft (tuned t) [+ random positions] | - | 3 | 96.72 | 96.78 | 12 | 13 | 1.0 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft [+ regenerate each epoch] | - | 1 | 97.3 | 97.04 | 19 | 15 | 0.6076 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU majority [+ regenerate each epoch] | - | 1 | 97.3 | 97.04 | 20 | 16 | 0.6177 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU weighted [+ regenerate each epoch] | - | 1 | 97.3 | 97.04 | 19 | 15 | 0.6076 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft (tuned t) [+ regenerate each epoch] | - | 1 | 97.3 | 96.78 | 19 | 11 | 0.2005 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft [+ regenerate each epoch] | - | 2 | 96.27 | 96.98 | 12 | 23 | 0.0895 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU majority [+ regenerate each epoch] | - | 2 | 96.27 | 96.46 | 18 | 21 | 0.7493 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU weighted [+ regenerate each epoch] | - | 2 | 96.27 | 96.98 | 12 | 23 | 0.0895 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft (tuned t) [+ regenerate each epoch] | - | 2 | 96.27 | 96.65 | 7 | 13 | 0.2632 | False |
| best single (DistilmBERT, by val F1) vs Ens. WU soft [+ regenerate each epoch] | - | 3 | 96.01 | 96.14 | 16 | 18 | 0.8642 | False |
| best single (DistilmBERT, by val F1) vs Ens. WU majority [+ regenerate each epoch] | - | 3 | 96.01 | 95.75 | 23 | 19 | 0.644 | False |
| best single (DistilmBERT, by val F1) vs Ens. WU weighted [+ regenerate each epoch] | - | 3 | 96.01 | 96.14 | 16 | 18 | 0.8642 | False |
| best single (DistilmBERT, by val F1) vs Ens. WU soft (tuned t) [+ regenerate each epoch] | - | 3 | 96.01 | 95.88 | 14 | 12 | 0.845 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft [GWEN 2.0 (5 words)] | - | 1 | 97.43 | 97.17 | 15 | 11 | 0.5572 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU majority [GWEN 2.0 (5 words)] | - | 1 | 97.43 | 97.55 | 10 | 12 | 0.8318 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU weighted [GWEN 2.0 (5 words)] | - | 1 | 97.43 | 97.17 | 15 | 11 | 0.5572 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft (tuned t) [GWEN 2.0 (5 words)] | - | 1 | 97.43 | 97.3 | 17 | 15 | 0.8601 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft [GWEN 2.0 (5 words)] | - | 2 | 96.78 | 97.04 | 13 | 17 | 0.5847 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU majority [GWEN 2.0 (5 words)] | - | 2 | 96.78 | 96.85 | 15 | 16 | 1.0 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU weighted [GWEN 2.0 (5 words)] | - | 2 | 96.78 | 97.04 | 13 | 17 | 0.5847 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft (tuned t) [GWEN 2.0 (5 words)] | - | 2 | 96.78 | 97.04 | 9 | 13 | 0.5235 | False |
| best single (DistilmBERT, by val F1) vs Ens. WU soft [GWEN 2.0 (5 words)] | - | 3 | 96.27 | 96.85 | 13 | 22 | 0.1755 | False |
| best single (DistilmBERT, by val F1) vs Ens. WU majority [GWEN 2.0 (5 words)] | - | 3 | 96.27 | 96.78 | 8 | 16 | 0.1516 | False |
| best single (DistilmBERT, by val F1) vs Ens. WU weighted [GWEN 2.0 (5 words)] | - | 3 | 96.27 | 96.85 | 13 | 22 | 0.1755 | False |
| best single (DistilmBERT, by val F1) vs Ens. WU soft (tuned t) [GWEN 2.0 (5 words)] | - | 3 | 96.27 | 96.78 | 12 | 20 | 0.2153 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft [GWEN 2.0 (20 words)] | - | 1 | 96.2 | 96.4 | 19 | 22 | 0.7552 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU majority [GWEN 2.0 (20 words)] | - | 1 | 96.2 | 96.01 | 24 | 21 | 0.766 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU weighted [GWEN 2.0 (20 words)] | - | 1 | 96.2 | 96.4 | 19 | 22 | 0.7552 | False |
| best single (XLM-R (warm-up), by val F1) vs Ens. WU soft (tuned t) [GWEN 2.0 (20 words)] | - | 1 | 96.2 | 96.33 | 14 | 16 | 0.8555 | False |
| best single (DistilmBERT, by val F1) vs Ens. WU soft [GWEN 2.0 (20 words)] | - | 2 | 95.37 | 95.95 | 12 | 21 | 0.1628 | False |
| best single (DistilmBERT, by val F1) vs Ens. WU majority [GWEN 2.0 (20 words)] | - | 2 | 95.37 | 96.01 | 8 | 18 | 0.0755 | False |
| best single (DistilmBERT, by val F1) vs Ens. WU weighted [GWEN 2.0 (20 words)] | - | 2 | 95.37 | 95.95 | 12 | 21 | 0.1628 | False |
| best single (DistilmBERT, by val F1) vs Ens. WU soft (tuned t) [GWEN 2.0 (20 words)] | - | 2 | 95.37 | 96.14 | 12 | 24 | 0.0652 | False |
| best single (DistilmBERT, by val F1) vs Ens. WU soft [GWEN 2.0 (20 words)] | - | 3 | 94.72 | 95.56 | 11 | 24 | 0.041 | True |
| best single (DistilmBERT, by val F1) vs Ens. WU majority [GWEN 2.0 (20 words)] | - | 3 | 94.72 | 94.72 | 11 | 11 | 1.0 | False |
| best single (DistilmBERT, by val F1) vs Ens. WU weighted [GWEN 2.0 (20 words)] | - | 3 | 94.72 | 95.43 | 13 | 24 | 0.0989 | False |
| best single (DistilmBERT, by val F1) vs Ens. WU soft (tuned t) [GWEN 2.0 (20 words)] | - | 3 | 94.72 | 95.82 | 19 | 36 | 0.03 | True |

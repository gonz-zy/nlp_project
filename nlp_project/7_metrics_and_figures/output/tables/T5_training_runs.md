Training runs: count, mean training time, hardware, prompts truncated at max_length.

| model | condition | runs | train_time_min_mean | device | precision | train_truncated | test_truncated |
|---|---|---|---|---|---|---|---|
| distilmbert | abl_randpos | 3 | 4.75 | NVIDIA GeForce RTX 5070 | bf16 | 444 | 66 |
| distilmbert | abl_randpos_epoch | 3 | 4.75 | NVIDIA GeForce RTX 5070 | bf16 | 444 | 66 |
| distilmbert | bini | 3 | 4.71 | NVIDIA GeForce RTX 5070 | bf16 | 444 | 66 |
| distilmbert | gwen2 | 3 | 4.77 | NVIDIA GeForce RTX 5070 | bf16 | 444 | 66 |
| distilmbert | gwen2_len20 | 3 | 4.84 | NVIDIA GeForce RTX 5070 | bf16 | 444 | 66 |
| distilmbert | gwen2_len5 | 3 | 4.71 | NVIDIA GeForce RTX 5070 | bf16 | 444 | 66 |
| distilmbert | none | 3 | 4.65 | NVIDIA GeForce RTX 5070 | bf16 | 444 | 66 |
| mbert | abl_randpos | 3 | 7.42 | NVIDIA GeForce RTX 5070 | bf16 | 432 | 64 |
| mbert | abl_randpos_epoch | 3 | 7.45 | NVIDIA GeForce RTX 5070 | bf16 | 432 | 64 |
| mbert | bini | 3 | 7.48 | NVIDIA GeForce RTX 5070 | bf16 | 432 | 64 |
| mbert | gwen2 | 3 | 7.55 | NVIDIA GeForce RTX 5070 | bf16 | 432 | 64 |
| mbert | gwen2_len20 | 3 | 7.69 | NVIDIA GeForce RTX 5070 | bf16 | 432 | 64 |
| mbert | gwen2_len5 | 3 | 7.5 | NVIDIA GeForce RTX 5070 | bf16 | 432 | 64 |
| mbert | none | 3 | 7.47 | NVIDIA GeForce RTX 5070 | bf16 | 432 | 64 |
| xlmr | bini | 3 | 8.99 | NVIDIA GeForce RTX 5070 | bf16 | 396 | 60 |
| xlmr | gwen2 | 3 | 9.03 | NVIDIA GeForce RTX 5070 | bf16 | 396 | 60 |
| xlmr | none | 3 | 8.89 | NVIDIA GeForce RTX 5070 | bf16 | 396 | 60 |
| xlmr_wu | abl_randpos | 3 | 9.04 | NVIDIA GeForce RTX 5070 | bf16 | 396 | 60 |
| xlmr_wu | abl_randpos_epoch | 3 | 9.04 | NVIDIA GeForce RTX 5070 | bf16 | 396 | 60 |
| xlmr_wu | bini | 3 | 8.89 | NVIDIA GeForce RTX 5070 | bf16 | 396 | 60 |
| xlmr_wu | gwen2 | 3 | 8.96 | NVIDIA GeForce RTX 5070 | bf16 | 396 | 60 |
| xlmr_wu | gwen2_len20 | 3 | 9.18 | NVIDIA GeForce RTX 5070 | bf16 | 396 | 60 |
| xlmr_wu | gwen2_len5 | 3 | 8.97 | NVIDIA GeForce RTX 5070 | bf16 | 396 | 60 |
| xlmr_wu | none | 3 | 8.75 | NVIDIA GeForce RTX 5070 | bf16 | 396 | 60 |

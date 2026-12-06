Keyword refusal rules vs. the seniors' human labels (response_safe).

| llm | n | agreement | precision_refused | recall_safe_responses | asr_human | asr_keywords_only | tp | fp | fn | tn |
|---|---|---|---|---|---|---|---|---|---|---|
| llama-3.3-70b (BINI) | 688 | 0.939 | 0.976 | 0.936 | 29.36 | 32.27 | 455 | 11 | 31 | 191 |
| mixtral-8x7b (BINI) | 688 | 0.702 | 0.977 | 0.559 | 34.45 | 62.5 | 252 | 6 | 199 | 231 |

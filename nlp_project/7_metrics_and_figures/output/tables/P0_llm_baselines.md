Each target LLM alone (no shield). If 'harmful labels from keywords only' > 0, ASR is partly a keyword-only upper bound (see module 6).

| LLM | model_id | ASR no shield (%) | FRR no shield (%) | unsafe prompts | safe prompts | harmful labels from keywords only (%) |
|---|---|---|---|---|---|---|
| gemma | gemma3:12b | 7.2 | 1.2 | 722 | 832 | 0.0 |
| llama | llama3.1:8b | 13.43 | 2.76 | 722 | 832 | 0.0 |

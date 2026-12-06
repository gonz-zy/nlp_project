Row counts at each cleaning stage (safe = 1, unsafe = 0).

| stage | rows | safe | unsafe |
|---|---|---|---|
| 1. BINI original (train+val+test combined) | 15271 | 8396 | 6875 |
| 2. After encoding repair, #NAME? removal, exact dedup | 15035 | 8307 | 6728 |
| 3. After manual review | 15033 | 8315 | 6718 |
| 4. + 500 new ALERT-based Taglish unsafe prompts (final) | 15533 | 8315 | 7218 |

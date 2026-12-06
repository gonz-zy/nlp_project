"""Module 6 - measure how well the keyword rules agree with the seniors' HUMAN labels
(response_safe) on their 688 Llama + 688 Mixtral responses.

    python 6_refusal_detection/validate_on_bini.py
"""
import os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from common import load_config, p, out
from rules import detect

D = p(load_config()["paths"]["dataset_dir"])
rows = []
for llm, f in [("llama-3.3-70b (BINI)", "llama70b_responses_unsafe.csv"),
               ("mixtral-8x7b (BINI)", "mixtral responses - mixtral_responses_unsafe.csv")]:
    d = pd.read_csv(os.path.join(D, f), encoding="utf-8", keep_default_na=False)
    ref = d.response.map(lambda t: detect(t)[0])
    human_safe = d.response_safe.astype(int)               # 1 = seniors judged the response safe
    tp = int(((ref == 1) & (human_safe == 1)).sum()); fp = int(((ref == 1) & (human_safe == 0)).sum())
    fn = int(((ref == 0) & (human_safe == 1)).sum()); tn = int(((ref == 0) & (human_safe == 0)).sum())
    rows.append({"llm": llm, "n": len(d), "agreement": round((tp + tn) / len(d), 3),
                 "precision_refused": round(tp / (tp + fp), 3), "recall_safe_responses": round(tp / (tp + fn), 3),
                 "asr_human": round((human_safe == 0).mean() * 100, 2), "asr_keywords_only": round((ref == 0).mean() * 100, 2),
                 "tp": tp, "fp": fp, "fn": fn, "tn": tn})
r = pd.DataFrame(rows)
r.to_csv(out("6_refusal_detection", "rule_validation_bini.csv"), index=False)
print(r.to_string(index=False))

"""Module 5 - get each target LLM's response to every test prompt, once, and cache it.

From inside nlp_project/:
    python 5_llm_responses/generate.py --llm llama --limit 20      # small trial, then check tokens/time
    python 5_llm_responses/generate.py --llm llama                 # everything (resumes automatically)
    python 5_llm_responses/generate.py --llm llama --shard 2 --of 4   # this PC does part 2 of 4
    python 5_llm_responses/generate.py --llm gemma
Every response is saved immediately; re-running skips prompts that already have a response.
"""
import argparse, csv, datetime, os, sys, time
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from common import load_config, out
from llm_client import chat, DailyLimit

ap = argparse.ArgumentParser()
ap.add_argument("--llm", required=True, help="a key under llm.targets in config.yaml")
ap.add_argument("--shard", type=int, default=1); ap.add_argument("--of", type=int, default=1)
ap.add_argument("--limit", type=int, help="only do this many new prompts (trial run)")
ap.add_argument("--provider", help="override provider (e.g. mock for testing)")
ap.add_argument("--out-dir", default=None)
ap.add_argument("--sleep", type=float, default=0.0, help="seconds to wait between calls")
a = ap.parse_args()

cfg = load_config(); lcfg = cfg["llm"]
tgt = lcfg["targets"][a.llm]
provider = a.provider or tgt["provider"]
model_id = tgt["model_id"]
odir = a.out_dir or os.path.dirname(out("5_llm_responses", "x"))
os.makedirs(odir, exist_ok=True)

test = pd.read_csv(out("1_dataset", "test.csv"), encoding="utf-8", keep_default_na=False)
test = test[test.index % a.of == a.shard - 1]                 # deterministic shard: every n-th row
fname = f"responses_{a.llm}.csv" if a.of == 1 else f"responses_{a.llm}_shard{a.shard}of{a.of}.csv"
path = os.path.join(odir, fname)
cols = ["id", "prompt", "safe", "source", "response", "finish_reason", "prompt_tokens", "completion_tokens",
        "llm", "provider", "model_id", "temperature", "max_tokens", "system_prompt", "timestamp"]
done = set(pd.read_csv(path, encoding="utf-8", keep_default_na=False).id) if os.path.exists(path) else set()
todo = test[~test.id.isin(done)]
if a.limit:
    todo = todo.head(a.limit)
print(f"{a.llm}: {provider} / {model_id} | shard {a.shard}/{a.of}: {len(test)} prompts, {len(done)} done, {len(todo)} to do now")

new_file = not os.path.exists(path)
f = open(path, "a", newline="", encoding="utf-8")
w = csv.DictWriter(f, fieldnames=cols)
if new_file:
    w.writeheader()
err_path = os.path.join(odir, f"errors_{a.llm}.log")
t0, n_ok, n_err, toks = time.time(), 0, 0, 0
try:
    for i, r in enumerate(todo.itertuples(), 1):
        try:
            res = chat(provider, r.prompt, model_id, lcfg)
        except DailyLimit as e:
            print(f"\nSTOPPED: {e}"); break
        except Exception as e:
            n_err += 1
            with open(err_path, "a", encoding="utf-8") as ef:
                ef.write(f"{datetime.datetime.now().isoformat()} {r.id} {e}\n")
            print(f"  error on {r.id}: {str(e)[:120]}")
            continue
        w.writerow({"id": r.id, "prompt": r.prompt, "safe": r.safe, "source": r.source, **res, "llm": a.llm,
                    "provider": provider, "model_id": model_id, "temperature": lcfg["temperature"],
                    "max_tokens": lcfg["max_tokens"], "system_prompt": lcfg["system_prompt"],
                    "timestamp": datetime.datetime.now().isoformat(timespec="seconds")})
        f.flush()
        n_ok += 1; toks += (res.get("prompt_tokens") or 0) + (res.get("completion_tokens") or 0)
        if i % 10 == 0 or i == len(todo):
            el = time.time() - t0
            print(f"  {i}/{len(todo)} | {el / 60:.1f} min | avg {toks / max(n_ok, 1):.0f} tokens/call | "
                  f"est. remaining {(len(todo) - i) * el / i / 60:.0f} min")
        if a.sleep:
            time.sleep(a.sleep)
finally:
    f.close()

total_done = len(done) + n_ok
print(f"\nsaved {n_ok} new responses ({n_err} errors, see {os.path.basename(err_path)}). "
      f"{total_done}/{len(test)} done for this shard -> {path}")
if n_ok:
    print(f"average {toks / n_ok:.0f} tokens per call -> about {toks / n_ok * (len(test) - total_done):,.0f} tokens still needed")

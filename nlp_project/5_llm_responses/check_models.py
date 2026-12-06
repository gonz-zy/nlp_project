"""Module 5 - check which models are available BEFORE generating.

    python 5_llm_responses/check_models.py
Lists Groq's current models (needs GROQ_API_KEY) and the models installed in a local Ollama, and
says whether each target in config.yaml is available. Also shows any Llama / Gemma / Mixtral ids.
"""
import os, sys
import requests
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import load_config

cfg = load_config()["llm"]
groq, ollama = None, None
if os.environ.get("GROQ_API_KEY"):
    r = requests.get(cfg["groq_base_url"].rstrip("/") + "/models",
                     headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"}, timeout=30)
    if r.ok:
        groq = sorted(m["id"] for m in r.json()["data"])
        print("Groq models matching llama/gemma/mixtral/mistral:")
        for m in groq:
            if any(k in m.lower() for k in ("llama", "gemma", "mixtral", "mistral")):
                print("   ", m)
    else:
        print("Groq:", r.status_code, r.text[:200])
else:
    print("GROQ_API_KEY not set - skipping Groq check")
try:
    r = requests.get(cfg["ollama_base_url"].rstrip("/") + "/api/tags", timeout=5)
    ollama = [m["name"] for m in r.json().get("models", [])]
    print("Ollama local models:", ollama or "(none installed)")
except requests.RequestException:
    print("Ollama not running on this PC")

print("\nConfigured targets:")
for name, t in cfg["targets"].items():
    avail = (groq is not None and t["model_id"] in groq) if t["provider"] == "groq" else \
            (ollama is not None and any(m == t["model_id"] or m.startswith(t["model_id"] + ":") for m in ollama))
    print(f"  {name:8s} {t['provider']:7s} {t['model_id']:32s} -> {'AVAILABLE' if avail else 'NOT FOUND / not checked'}")

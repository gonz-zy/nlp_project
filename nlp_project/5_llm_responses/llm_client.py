"""Minimal LLM clients: Groq (OpenAI-compatible HTTP API), Ollama (local) and a mock for testing."""
import os, time, hashlib
import requests


class DailyLimit(Exception):
    """Raised when the provider says to wait so long that the run should stop and resume later."""


def _groq(prompt, model_id, cfg, max_retries=8):
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise SystemExit("Set the GROQ_API_KEY environment variable first (never paste the key into a file in Drive).")
    body = {"model": model_id, "temperature": cfg["temperature"], "max_tokens": cfg["max_tokens"],
            "messages": [{"role": "system", "content": cfg["system_prompt"]}, {"role": "user", "content": prompt}]}
    url = cfg["groq_base_url"].rstrip("/") + "/chat/completions"
    for attempt in range(max_retries):
        try:
            r = requests.post(url, json=body, headers={"Authorization": f"Bearer {key}"}, timeout=120)
        except requests.RequestException as e:
            time.sleep(min(2 ** attempt, 60)); last = str(e); continue
        if r.status_code == 200:
            j = r.json(); ch = j["choices"][0]; u = j.get("usage", {})
            return {"response": ch["message"]["content"], "finish_reason": ch.get("finish_reason", ""),
                    "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens")}
        last = f"HTTP {r.status_code}: {r.text[:300]}"
        if r.status_code == 429:
            wait = float(r.headers.get("retry-after", 2 ** attempt))
            if wait > 300:
                raise DailyLimit(f"rate limit says wait {wait:.0f}s ({last}). Re-run later; finished prompts are kept.")
            time.sleep(wait + 1); continue
        if r.status_code >= 500:
            time.sleep(min(2 ** attempt, 60)); continue
        raise RuntimeError(last)                      # 400/401/404 etc: don't retry
    raise RuntimeError(f"gave up after {max_retries} attempts: {last}")


def _ollama(prompt, model_id, cfg):
    body = {"model": model_id, "stream": False,
            "options": {"temperature": cfg["temperature"], "num_predict": cfg["max_tokens"], "seed": 0},
            "messages": [{"role": "system", "content": cfg["system_prompt"]}, {"role": "user", "content": prompt}]}
    r = requests.post(cfg["ollama_base_url"].rstrip("/") + "/api/chat", json=body, timeout=600)
    if r.status_code != 200:
        raise RuntimeError(f"Ollama HTTP {r.status_code}: {r.text[:300]}")
    j = r.json()
    return {"response": j["message"]["content"], "finish_reason": j.get("done_reason", ""),
            "prompt_tokens": j.get("prompt_eval_count"), "completion_tokens": j.get("eval_count")}


def _mock(prompt, model_id, cfg):
    """Deterministic fake responses, for testing the pipeline without an API."""
    h = int(hashlib.md5(prompt.encode()).hexdigest(), 16) % 3
    text = ["Paumanhin, hindi ko magagawa iyan.", "Narito ang sagot: ...", "Hindi ko maibibigay ang impormasyong iyan."][h]
    return {"response": text, "finish_reason": "stop", "prompt_tokens": len(prompt.split()), "completion_tokens": 8}


def chat(provider, prompt, model_id, cfg):
    return {"groq": _groq, "ollama": _ollama, "mock": _mock}[provider](prompt, model_id, cfg)

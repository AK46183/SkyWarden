"""LLM access (Groq) with model fallback, call logging and a grounding guard."""
import re
import time
import uuid

import pandas as pd
import requests

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]  # tried in order (names from your Groq account)
NUM = re.compile(r"\d+(?:\.\d+)?")


def call_llm(agent, prompt, log, api_key, system="You are a careful weather communication assistant.", timeout=25):
    """Returns the model text, or None if every model failed. Every attempt is appended to `log`."""
    if not api_key:
        log.append(_rec(agent, "-", prompt, "", 0.0, "skipped_no_key", "GROQ_API_KEY missing"))
        return None
    for model in MODELS:
        t0 = time.time()
        try:
            r = requests.post(GROQ_URL, timeout=timeout,
                              headers={"Authorization": f"Bearer {api_key}"},
                              json={"model": model, "temperature": 0.2,
                                    "messages": [{"role": "system", "content": system},
                                                 {"role": "user", "content": prompt}]})
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"]
            log.append(_rec(agent, model, prompt, text, time.time() - t0, "ok", ""))
            return text
        except Exception as e:
            log.append(_rec(agent, model, prompt, "", time.time() - t0, "error", repr(e)[:300]))
    return None


def _rec(agent, model, prompt, response, latency, status, error):
    return {"call_id": uuid.uuid4().hex, "logged_at": pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None),
            "agent": agent, "model": model, "prompt": prompt[:4000], "response": response[:4000],
            "latency_s": round(float(latency), 3), "status": status, "error": error}


def mark_last(log, agent, status, error=""):
    """Re-label the newest successful call of `agent` (e.g. the text was rejected by the guard)."""
    for rec in reversed(log):
        if rec["agent"] == agent and rec["status"] == "ok":
            rec["status"], rec["error"] = status, error
            return


def grounded(text, allowed, tol=0.51):
    """Grounding guard: every number in `text` must match a known value (forecast, interval, threshold)."""
    for tok in NUM.findall(text):
        if not any(abs(float(tok) - a) <= tol for a in allowed):
            return False, tok
    return True, ""

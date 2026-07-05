"""
Real client for the remote model via the Fireworks AI API
(OpenAI-compatible chat completions). This is the path that actually
spends tokens against the score, so keep max_tokens tight and log real
usage from the API response rather than estimating it.
"""
import time
import requests

import config

SYSTEM_PROMPT = "Answer the user's question as briefly and accurately as possible."


def ask(prompt: str) -> dict:
    """Returns {"answer": str, "tokens": int} -- tokens is the real
    prompt+completion total reported by Fireworks, not an estimate."""
    if not config.FIREWORKS_API_KEY:
        raise RuntimeError("FIREWORKS_API_KEY not set -- see .env.example")

    payload = {
        "model": config.FIREWORKS_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": config.REMOTE_MAX_TOKENS,
    }
    headers = {"Authorization": f"Bearer {config.FIREWORKS_API_KEY}"}

    last_err = None
    for attempt in range(config.MAX_RETRIES):
        try:
            resp = requests.post(config.FIREWORKS_URL, json=payload,
                                  headers=headers, timeout=config.REQUEST_TIMEOUT_S)
            resp.raise_for_status()
            data = resp.json()
            answer = data["choices"][0]["message"]["content"].strip()
            tokens = data.get("usage", {}).get("total_tokens", 0)
            return {"answer": answer, "tokens": tokens}
        except Exception as e:  # noqa: BLE001 -- retry on any transient/network error
            last_err = e
            time.sleep(0.5 * (attempt + 1))

    raise RuntimeError(f"Fireworks API call failed after {config.MAX_RETRIES} attempts: {last_err}")

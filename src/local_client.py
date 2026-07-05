"""
Real client for the local model. Talks to any OpenAI-compatible chat
endpoint (vLLM, SGLang, etc.) -- point LOCAL_MODEL_URL at your AMD
Developer Cloud instance once it's running.

The prompt asks for a confidence score in the same response so we get
correctness signal AND calibration signal in a single free (local) call.
"""
import re
import time
import requests

import config

CONFIDENCE_RE = re.compile(r"CONFIDENCE:\s*(\d{1,3})", re.IGNORECASE)
ANSWER_RE = re.compile(r"ANSWER:\s*(.+?)(?:\n|$)", re.IGNORECASE | re.DOTALL)

SYSTEM_PROMPT = (
    "Answer the user's question as briefly as possible. "
    "Respond in exactly this format:\n"
    "ANSWER: <your answer>\n"
    "CONFIDENCE: <integer 0-100, how sure you are ANSWER is correct>"
)


def ask(prompt: str) -> dict:
    """Returns {"answer": str, "confidence": int, "tokens": 0}. Tokens are
    always 0 here -- local inference counts as zero toward the score."""
    payload = {
        "model": config.LOCAL_MODEL_NAME,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": 80,
    }

    last_err = None
    for attempt in range(config.MAX_RETRIES):
        try:
            resp = requests.post(config.LOCAL_MODEL_URL, json=payload,
                                  timeout=config.REQUEST_TIMEOUT_S)
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"]
            return _parse(text)
        except Exception as e:  # noqa: BLE001 -- want to retry on any transient error
            last_err = e
            time.sleep(0.5 * (attempt + 1))

    raise RuntimeError(f"local model unreachable at {config.LOCAL_MODEL_URL}: {last_err}")


def _parse(text: str) -> dict:
    ans_match = ANSWER_RE.search(text)
    conf_match = CONFIDENCE_RE.search(text)
    answer = ans_match.group(1).strip() if ans_match else text.strip()
    confidence = int(conf_match.group(1)) if conf_match else 0  # unparsable -> escalate
    confidence = max(0, min(100, confidence))
    return {"answer": answer, "confidence": confidence, "tokens": 0}

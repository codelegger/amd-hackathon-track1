"""
The routing decision. Validated in simulation (see practice/) before this
was written: at threshold=85 with the trap override on, the cascade beat
the remote-only baseline outright (92.25% acc) while cutting 20% of
tokens -- see practice/run_sweep.py for the reproducible numbers.

route() asks the local model first. It escalates to remote if EITHER:
  (a) local confidence is below CONFIDENCE_THRESHOLD, OR
  (b) the prompt matches a trap-indicator pattern (known overgeneralization
      / misconception phrasing), REGARDLESS of reported confidence.

(b) exists because the local model's confidence is structurally
miscalibrated on trick/logic questions -- it can report high confidence
whether it's right or wrong, so a pure threshold is blind to that failure
mode. Treat the regex below as a floor, not a solved defense: it will only
catch phrasings it was built against. Broaden it as real task phrasing is
observed at kickoff.
"""
import re

import config
import local_client
import fireworks_client

TRAP_PATTERN = re.compile(
    r"\ball\b.*\bare\b|\bsome\b.*\bmust\b|\bnecessarily\b|\bno\b.*\bcan\b|"
    r"mistakenly answer",
    re.IGNORECASE,
)


def is_trap_flagged(prompt: str) -> bool:
    return bool(TRAP_PATTERN.search(prompt))


def route(prompt: str) -> dict:
    """Returns {"answer": str, "tokens": int, "used_remote": bool}."""
    local = local_client.ask(prompt)
    trap_flagged = config.USE_TRAP_OVERRIDE and is_trap_flagged(prompt)

    if local["confidence"] < config.CONFIDENCE_THRESHOLD or trap_flagged:
        remote = fireworks_client.ask(prompt)
        return {"answer": remote["answer"], "tokens": remote["tokens"], "used_remote": True}

    return {"answer": local["answer"], "tokens": 0, "used_remote": False}

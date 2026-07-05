"""
router.py -- the actual routing decision logic.

route() asks the local model first. It escalates to remote if EITHER:
  (a) local confidence is below `threshold`, OR
  (b) the prompt matches a trap-indicator pattern (overgeneralization /
      known-misconception language), REGARDLESS of reported confidence.

(b) exists because models.py shows local confidence is specifically
miscalibrated on logic_trap -- it reports 80-95 confidence whether it's
right or wrong. A pure confidence-threshold router cannot catch that; it
needs an independent, confidence-blind signal.
"""
import re
from sim_models import local_model, remote_model

# Overgeneralization / common-misconception language: "all X are Y",
# "some ... must", "necessarily", "no X can", well-known trap phrasing.
TRAP_PATTERN = re.compile(
    r"\ball\b.*\bare\b|\bsome\b.*\bmust\b|\bnecessarily\b|\bno\b.*\bcan\b|"
    r"mistakenly answer",
    re.IGNORECASE,
)


def is_trap_flagged(prompt: str) -> bool:
    return bool(TRAP_PATTERN.search(prompt))


def route(task, rng, threshold=70, use_trap_override=True):
    """
    Returns (answer, tokens_spent, used_remote, correct).

    task: dict with at least "prompt" and "category"
    rng:  seeded random.Random shared across the run for reproducibility
    threshold: local confidence (0-100) below which we escalate
    use_trap_override: if True, escalate on trap-keyword match regardless
                        of confidence
    """
    local = local_model(task, rng)
    trap_flagged = use_trap_override and is_trap_flagged(task["prompt"])

    if local["confidence"] < threshold or trap_flagged:
        remote = remote_model(task, rng)
        return remote["answer"], remote["tokens"], True, remote["correct"]

    return local["answer"], 0, False, local["correct"]

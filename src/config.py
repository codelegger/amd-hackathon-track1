"""
Central config. Update the values marked TODO on kickoff night once the
real model IDs and scoring env details are revealed.
"""
import os

# --- models (TODO: replace with the actual revealed model IDs at kickoff) ---
LOCAL_MODEL_URL = os.environ.get("LOCAL_MODEL_URL", "http://localhost:8000/v1/chat/completions")
LOCAL_MODEL_NAME = os.environ.get("LOCAL_MODEL_NAME", "gemma-3-4b-it")

FIREWORKS_API_KEY = os.environ.get("FIREWORKS_API_KEY", "")
FIREWORKS_MODEL = os.environ.get("FIREWORKS_MODEL", "accounts/fireworks/models/gemma3-27b")
FIREWORKS_URL = "https://api.fireworks.ai/inference/v1/chat/completions"

# --- router tuning (85 = knee-of-curve threshold found via practice/run_sweep.py) ---
CONFIDENCE_THRESHOLD = int(os.environ.get("CONFIDENCE_THRESHOLD", 85))
USE_TRAP_OVERRIDE = os.environ.get("USE_TRAP_OVERRIDE", "1") != "0"

# cap remote completion length -- most answers don't need more than this,
# and every token here counts against the score
REMOTE_MAX_TOKENS = int(os.environ.get("REMOTE_MAX_TOKENS", 60))

REQUEST_TIMEOUT_S = 30
MAX_RETRIES = 3

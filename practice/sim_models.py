"""
models.py -- stub local/remote "model" clients.

No real inference happens here and no network calls are made. Each function
draws from a seeded RNG to decide whether the (simulated) model answered
correctly, calibrated per-category to roughly match the accuracy profile a
~4B local Gemma-class model and a ~27B remote Gemma-class model would show.
The local model additionally emits a confidence score (0-100) that is
DELIBERATELY miscalibrated on logic_trap: it stays high (80-95) whether the
answer is right or wrong, which is the exact failure mode the router has to
defend against.

Where a real call would go is marked explicitly.
"""
import random

# ---- accuracy targets per category (Bernoulli p of a correct answer) ----
LOCAL_ACCURACY = {
    "trivia_classification": 0.90,
    "math_word_problem": 0.55,
    "logic_trap": 0.40,
}
REMOTE_ACCURACY = {
    "trivia_classification": 0.97,
    "math_word_problem": 0.90,
    "logic_trap": 0.85,
}

# remote token cost distribution (prompt+completion), sampled per call
REMOTE_TOKEN_MEAN = 230
REMOTE_TOKEN_SD = 40
REMOTE_TOKEN_MIN, REMOTE_TOKEN_MAX = 150, 350


def local_model(task, rng):
    """Simulated local (~4B) model. Always free (0 tokens)."""
    # real call would instead be, e.g.:
    #   resp = vllm_client.generate(prompt=task["prompt"], model="gemma-4b-local")
    p_correct = LOCAL_ACCURACY[task["category"]]
    correct = rng.random() < p_correct

    if task["category"] == "logic_trap":
        # Overconfident regardless of correctness -- the trap.
        confidence = rng.gauss(88, 6) if correct else rng.gauss(85, 8)
    elif task["category"] == "trivia_classification":
        confidence = rng.gauss(85, 8) if correct else rng.gauss(55, 15)
    else:  # math_word_problem
        confidence = rng.gauss(75, 10) if correct else rng.gauss(50, 15)

    confidence = max(1, min(99, round(confidence)))
    answer = "LOCAL_ANSWER" if correct else "LOCAL_WRONG_ANSWER"
    return {"answer": answer, "correct": correct, "confidence": confidence,
            "tokens": 0}


def remote_model(task, rng):
    """Simulated remote (~27B) model via Fireworks. Costs tokens."""
    # real call would instead be:
    #   resp = requests.post(
    #       "https://api.fireworks.ai/inference/v1/chat/completions",
    #       headers={"Authorization": f"Bearer {FIREWORKS_API_KEY}"},
    #       json={"model": "accounts/fireworks/models/gemma-27b-remote",
    #             "messages": [{"role": "user", "content": task["prompt"]}]},
    #   )
    p_correct = REMOTE_ACCURACY[task["category"]]
    correct = rng.random() < p_correct
    tokens = int(rng.gauss(REMOTE_TOKEN_MEAN, REMOTE_TOKEN_SD))
    tokens = max(REMOTE_TOKEN_MIN, min(REMOTE_TOKEN_MAX, tokens))
    answer = "REMOTE_ANSWER" if correct else "REMOTE_WRONG_ANSWER"
    return {"answer": answer, "correct": correct, "tokens": tokens}


if __name__ == "__main__":
    from tasks import generate_tasks
    rng = random.Random(1)
    tasks = generate_tasks()
    from collections import defaultdict
    hits = defaultdict(list)
    for t in tasks:
        r = local_model(t, rng)
        hits[t["category"]].append(r["correct"])
    for cat, vals in hits.items():
        print(cat, sum(vals) / len(vals))

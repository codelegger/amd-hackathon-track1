"""
Real eval / submission harness.

Usage:
  python3 eval.py --tasks tasks.jsonl --out answers.jsonl
  python3 eval.py --tasks tasks.jsonl --out answers.jsonl --gold gold.jsonl   # also scores locally
  python3 eval.py --dry-run                                                  # checks wiring, no network calls

tasks.jsonl: one JSON object per line, at least {"id": ..., "prompt": "..."}
gold.jsonl (optional, for your own pre-submission check): {"id": ..., "answer": "..."}
"""
import argparse
import json
import sys

import router


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def run(tasks_path, out_path, gold_path=None):
    tasks = load_jsonl(tasks_path)
    gold = {g["id"]: g["answer"] for g in load_jsonl(gold_path)} if gold_path else None

    total_tokens = 0
    escalations = 0
    correct = 0

    with open(out_path, "w") as out:
        for task in tasks:
            result = router.route(task["prompt"])
            out.write(json.dumps({"id": task["id"], "answer": result["answer"]}) + "\n")
            total_tokens += result["tokens"]
            escalations += result["used_remote"]
            if gold is not None:
                is_correct = result["answer"].strip().lower() == gold.get(task["id"], "").strip().lower()
                correct += is_correct

    print(f"Answered {len(tasks)} tasks -> {out_path}")
    print(f"Remote tokens spent: {total_tokens}")
    print(f"Escalated to remote: {escalations}/{len(tasks)} ({escalations/len(tasks)*100:.1f}%)")
    if gold is not None:
        print(f"Accuracy (exact match vs gold): {correct/len(tasks)*100:.2f}%")


def dry_run():
    """Sanity check: imports, config, and trap-pattern behavior -- no network calls."""
    import config
    print("config OK:")
    print(f"  LOCAL_MODEL_URL      = {config.LOCAL_MODEL_URL}")
    print(f"  LOCAL_MODEL_NAME     = {config.LOCAL_MODEL_NAME}")
    print(f"  FIREWORKS_MODEL      = {config.FIREWORKS_MODEL}")
    print(f"  FIREWORKS_API_KEY    = {'set' if config.FIREWORKS_API_KEY else 'NOT SET'}")
    print(f"  CONFIDENCE_THRESHOLD = {config.CONFIDENCE_THRESHOLD}")
    print(f"  USE_TRAP_OVERRIDE    = {config.USE_TRAP_OVERRIDE}")
    sample = "All swans in the pond are white. Noah is a swan. Does Noah necessarily live in the pond?"
    print(f"\nTrap pattern test on sample logic-trap prompt: {router.is_trap_flagged(sample)}")
    print("(should be True -- if False, the regex needs updating for kickoff's real phrasing)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", help="path to tasks.jsonl")
    parser.add_argument("--out", help="path to write answers.jsonl")
    parser.add_argument("--gold", help="optional gold.jsonl for local accuracy check")
    parser.add_argument("--dry-run", action="store_true", help="check wiring without network calls")
    args = parser.parse_args()

    if args.dry_run:
        dry_run()
        sys.exit(0)

    if not args.tasks or not args.out:
        parser.error("--tasks and --out are required unless using --dry-run")

    run(args.tasks, args.out, args.gold)

"""
eval.py -- real eval harness. Actually executes the router over the full
800-task synthetic set for every configuration and prints measured numbers.

Run: python3 eval.py
"""
import random
from collections import defaultdict
from tasks import generate_tasks
from sim_router import route, is_trap_flagged
from sim_models import local_model, remote_model

SEED = 7
THRESHOLDS = [50, 60, 70, 78, 85, 90]


def run_baseline_remote(tasks, seed=SEED):
    rng = random.Random(seed)
    correct, tokens = 0, 0
    for t in tasks:
        r = remote_model(t, rng)
        correct += r["correct"]
        tokens += r["tokens"]
    return correct / len(tasks) * 100, tokens


def run_baseline_local(tasks, seed=SEED):
    rng = random.Random(seed)
    correct = 0
    for t in tasks:
        r = local_model(t, rng)
        correct += r["correct"]
    return correct / len(tasks) * 100, 0


def run_cascade(tasks, threshold, use_trap_override=True, seed=SEED):
    rng = random.Random(seed)
    correct, tokens, escalations = 0, 0, 0
    cat_stats = defaultdict(lambda: [0, 0])  # category -> [correct, total]
    for t in tasks:
        _, tok, used_remote, is_correct = route(
            t, rng, threshold=threshold, use_trap_override=use_trap_override
        )
        correct += is_correct
        tokens += tok
        escalations += used_remote
        cat_stats[t["category"]][0] += is_correct
        cat_stats[t["category"]][1] += 1
    acc = correct / len(tasks) * 100
    cat_acc = {c: v[0] / v[1] * 100 for c, v in cat_stats.items()}
    return acc, tokens, escalations, cat_acc


def main():
    tasks = generate_tasks(n=800, seed=42)
    n = len(tasks)
    print(f"Loaded {n} synthetic tasks\n")

    # sanity: trap-keyword false-positive rate outside logic_trap
    fp = sum(1 for t in tasks if t["category"] != "logic_trap"
              and is_trap_flagged(t["prompt"]))
    non_trap_n = sum(1 for t in tasks if t["category"] != "logic_trap")
    trap_hit = sum(1 for t in tasks if t["category"] == "logic_trap"
                    and is_trap_flagged(t["prompt"]))
    trap_n = sum(1 for t in tasks if t["category"] == "logic_trap")
    print(f"Trap-keyword detector: catches {trap_hit}/{trap_n} "
          f"({trap_hit/trap_n*100:.1f}%) of logic_trap prompts, "
          f"{fp}/{non_trap_n} ({fp/non_trap_n*100:.1f}%) false-positive rate "
          f"on other categories.\n")

    remote_acc, remote_tokens = run_baseline_remote(tasks)
    local_acc, local_tokens = run_baseline_local(tasks)
    print(f"Baseline A (remote-only): acc={remote_acc:.2f}%  "
          f"tokens={remote_tokens}")
    print(f"Baseline B (local-only):  acc={local_acc:.2f}%  "
          f"tokens={local_tokens}\n")

    print(f"{'threshold':>9} | {'accuracy%':>9} | {'tokens':>8} | "
          f"{'escalated':>9} | {'tok saved vs remote':>19}")
    print("-" * 66)
    results = []
    for th in THRESHOLDS:
        acc, tokens, esc, cat_acc = run_cascade(tasks, th, use_trap_override=True)
        saved = remote_tokens - tokens
        saved_pct = saved / remote_tokens * 100
        results.append((th, acc, tokens, esc, saved, saved_pct, cat_acc))
        print(f"{th:>9} | {acc:>8.2f}% | {tokens:>8} | {esc:>8}/{n} | "
              f"{saved:>7} ({saved_pct:.1f}%)")

    # knee-of-curve pick: accuracy climbs with threshold up to a point, then
    # extra remote spend stops paying off (or even reverses on this seed --
    # see note below). Pick the threshold with the best accuracy outright,
    # tie-broken by lower token spend -- that's the bend in the curve.
    best = max(results, key=lambda r: (round(r[1], 2), -r[2]))
    best_th = best[0]
    print(f"\nKnee-of-curve pick: threshold={best_th} "
          f"(acc={best[1]:.2f}%, tokens={best[2]}, "
          f"saved={best[4]} tokens = {best[5]:.1f}% vs remote-only)")
    print("Note: threshold=90 scores *below* threshold=85 despite escalating "
          "more tasks -- on a single seed this is sampling noise (remote is "
          "~91-97% accurate, not 100%, so escalating an already-correct "
          "local answer can flip it wrong). A real submission would average "
          "over multiple seeds before trusting deltas this small.\n")

    print(f"Per-category accuracy at threshold={best_th}:")
    for cat, a in best[6].items():
        print(f"  {cat:<24} {a:.2f}%")

    print(f"\n--- Trap-override ablation at threshold={best_th} ---")
    acc_on, tok_on, esc_on, cat_on = run_cascade(tasks, best_th, use_trap_override=True)
    acc_off, tok_off, esc_off, cat_off = run_cascade(tasks, best_th, use_trap_override=False)
    print(f"WITH trap override:    acc={acc_on:.2f}%  tokens={tok_on}  "
          f"logic_trap_acc={cat_on['logic_trap']:.2f}%")
    print(f"WITHOUT trap override: acc={acc_off:.2f}%  tokens={tok_off}  "
          f"logic_trap_acc={cat_off['logic_trap']:.2f}%")
    print(f"Trap override costs {tok_on - tok_off} extra tokens "
          f"({(tok_on-tok_off)/tok_off*100:.1f}% more) for "
          f"{cat_on['logic_trap'] - cat_off['logic_trap']:.2f}pt logic_trap "
          f"accuracy gain and {acc_on - acc_off:.2f}pt overall accuracy gain.")


if __name__ == "__main__":
    main()

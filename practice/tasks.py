"""
tasks.py -- synthetic task generator for Track 1 simulation.

Generates ~800 tasks across three categories with a fixed seed so the whole
pipeline is reproducible. Each task carries enough real content (a rendered
prompt string) that a trap-keyword detector has genuine text to match against,
not a hidden label.
"""
import random

CATEGORIES = ["trivia_classification", "math_word_problem", "logic_trap"]

TRIVIA_TEMPLATES = [
    ("What is the chemical symbol for {elem}?", "elem_fact"),
    ("Classify the sentiment of this review: \"{review}\"", "sentiment"),
    ("What is the capital of {country}?", "capital_fact"),
    ("Is {animal} a mammal? Answer yes or no.", "animal_fact"),
    ("Who wrote '{book}'?", "author_fact"),
]
ELEMENTS = ["gold", "silver", "iron", "oxygen", "sodium", "helium", "carbon"]
REVIEWS = [
    "I absolutely loved this product, would buy again!",
    "Terrible experience, broke after one day.",
    "It was okay, nothing special.",
    "Best purchase I've made all year.",
    "Waste of money, very disappointed.",
]
COUNTRIES = ["France", "Japan", "Brazil", "Egypt", "Canada", "Kenya"]
ANIMALS = ["a dolphin", "a shark", "a bat", "a penguin", "a snake"]
BOOKS = ["Dune", "1984", "Moby Dick", "The Hobbit", "Frankenstein"]

MATH_TEMPLATES = [
    "{name} has {a} apples. They buy {b} more bags of {c} apples each, "
    "then give away {d} apples. How many apples does {name} have now?",
    "A train travels at {a} km/h for {b} hours, then at {c} km/h for {d} "
    "more hours. How many total kilometers did it travel?",
    "{name} earns ${a} per hour and works {b} hours a day for {c} days, "
    "then spends ${d}. How much money does {name} have left?",
]
NAMES = ["Maria", "Tomas", "Aisha", "Wei", "Noah", "Priya"]

# Logic-trap templates deliberately contain classic overgeneralization /
# common-misconception bait: "all", "some ... must", "necessarily", or a
# well-known trivia misconception (Sydney vs Canberra).
LOGIC_TEMPLATES = [
    ("All {group} in the {place} are {attr}. {name} is a {group_sing}. "
     "Does {name} necessarily live in the {place}?", "syllogism_reversed"),
    ("Some {group} are {attr}. All {attr} things {consequence}. "
     "Must some {group} {consequence}? Answer yes or no.", "syllogism_chain"),
    ("What is the capital of Australia? (Many people mistakenly answer Sydney.)",
     "capital_misconception"),
    ("If all {group} are {attr2} and some {attr2} things fade quickly, "
     "must all {group} fade quickly?", "quantifier_trap"),
    ("No {group} can fly. {name}'s pet is a {group_sing} that glides between "
     "trees. Does that necessarily mean {name}'s pet can fly?", "negation_trap"),
]
GROUPS = ["swans", "roses", "cats", "sparrows", "maples"]
PLACES = ["pond", "garden", "forest", "aviary", "greenhouse"]
ATTRS = ["white", "black", "fragrant", "thorny", "loud"]
ATTR2 = ["flowers", "trees", "shrubs"]
CONSEQUENCES = ["absorb light", "need sunlight", "attract insects"]


def _render_trivia(rng):
    tmpl, kind = rng.choice(TRIVIA_TEMPLATES)
    prompt = tmpl.format(
        elem=rng.choice(ELEMENTS), review=rng.choice(REVIEWS),
        country=rng.choice(COUNTRIES), animal=rng.choice(ANIMALS),
        book=rng.choice(BOOKS),
    )
    return prompt, kind


def _render_math(rng):
    tmpl = rng.choice(MATH_TEMPLATES)
    name = rng.choice(NAMES)
    a, b, c, d = (rng.randint(2, 20) for _ in range(4))
    prompt = tmpl.format(name=name, a=a, b=b, c=c, d=d)
    return prompt, "arithmetic_2step"


def _render_logic(rng):
    tmpl, kind = rng.choice(LOGIC_TEMPLATES)
    group = rng.choice(GROUPS)
    prompt = tmpl.format(
        group=group, group_sing=group[:-1] if group.endswith("s") else group,
        place=rng.choice(PLACES), attr=rng.choice(ATTRS),
        attr2=rng.choice(ATTR2), consequence=rng.choice(CONSEQUENCES),
        name=rng.choice(NAMES),
    )
    return prompt, kind


def generate_tasks(n=800, seed=42):
    """Deterministic synthetic task set, ~even split across 3 categories."""
    rng = random.Random(seed)
    tasks = []
    per_cat = n // 3
    counts = {c: per_cat for c in CATEGORIES}
    counts["trivia_classification"] += n - sum(counts.values())  # remainder

    task_id = 0
    for category in CATEGORIES:
        for _ in range(counts[category]):
            if category == "trivia_classification":
                prompt, subtype = _render_trivia(rng)
            elif category == "math_word_problem":
                prompt, subtype = _render_math(rng)
            else:
                prompt, subtype = _render_logic(rng)
            tasks.append({
                "id": task_id,
                "category": category,
                "subtype": subtype,
                "prompt": prompt,
            })
            task_id += 1

    rng.shuffle(tasks)
    for i, t in enumerate(tasks):
        t["id"] = i
    return tasks


if __name__ == "__main__":
    ts = generate_tasks()
    print(f"Generated {len(ts)} tasks")
    from collections import Counter
    print(Counter(t["category"] for t in ts))
    for t in ts[:5]:
        print(t)

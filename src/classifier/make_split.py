"""Split the prompts into a training set (80%) and a test set (20%).

Split by prompt, so all answers to a prompt land on the same side (the
classifier is never tested on near-copies of what it learned from), and
stratified by category, so both sides have the same mix. Writes
data/splits/split.json.
"""
import json
import random
from pathlib import Path

PROMPTS = Path("data/prompts/prompts.jsonl")
OUTPUT = Path("data/splits/split.json")
SEED = 5668            # Course number
TEST_SHARE = 0.2     # 20% of each category goes to the test set


def load_prompt_ids():
    """Group the prompt IDs by category.

    Example result: {"email": ["email-0001", ...], "qa": [...], ...}
    """
    by_category = {}
    with open(PROMPTS, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            by_category.setdefault(row["category"], []).append(
                row["prompt_id"])
    return by_category


def split_ids(by_category, test_share, seed):
    """Shuffle each category's IDs and cut off test_share of them.

    IDs are sorted before shuffling so the result depends only on the
    seed, not on the order of lines in the prompts file.
    Returns (train_ids, test_ids), each sorted.
    """
    rng = random.Random(seed)
    train, test = [], []
    for category in sorted(by_category):
        ids = sorted(by_category[category])
        rng.shuffle(ids)
        n_test = round(len(ids) * test_share)
        test += ids[:n_test]
        train += ids[n_test:]
    return sorted(train), sorted(test)


def main():
    train, test = split_ids(load_prompt_ids(), TEST_SHARE, SEED)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as f:
        json.dump({"seed": SEED, "test_share": TEST_SHARE,
                   "train": train, "test": test}, f, indent=2)
        f.write("\n")

    print(f"Wrote {OUTPUT}: {len(train)} train, {len(test)} test prompts")
    for category in ["qa", "email", "story"]:
        n_train = sum(1 for p in train if p.startswith(category))
        n_test = sum(1 for p in test if p.startswith(category))
        print(f"  {category}: {n_train} train, {n_test} test")


if __name__ == "__main__":
    main()
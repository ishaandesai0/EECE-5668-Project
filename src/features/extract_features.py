"""Turn each piece of writing into a row of style numbers (RQ1, version 1).

Reads the human references from data/prompts/prompts.jsonl, plus any AI
responses in data/raw_responses/<model>/<prompt_id>/gen_<k>.json.
Writes one row per text to results/tables/features.csv.
Counts are per 100 words so longer texts don't look "more stylish".
"""
import csv
import json
import re
import statistics
from pathlib import Path

PROMPTS = Path("data/prompts/prompts.jsonl")
RESPONSES = Path("data/raw_responses")
OUTPUT = Path("results/tables/features.csv")

# Starter list of words often flagged as overused by LLMs (e.g. "delve",
# from Kobak et al., 2024). To refine against the literature later.
# Matched by word beginnings: "delv" catches delve, delves, delved, delving.
AI_WORDS = ["delv", "crucial", "intricat", "pivotal", "showcas", "underscor",
            "notabl", "meticulous", "comprehensive", "realm", "tapestr",
            "furthermore", "moreover"]

# Words that soften a claim.
HEDGES = ["perhaps", "possibly", "might", "arguably", "likely", "generally",
          "typically", "somewhat", "often"]


# ---------------------------------------------------------------- helpers

def get_words(text):
    """Lowercase words, with punctuation removed."""
    return re.findall(r"[a-z']+", text.lower().replace("\u2019", "'"))


def get_sentences(text):
    """Split on . ! ? or a line break."""
    pieces = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p for p in pieces if get_words(p)]


def per_100(count, n_words):
    return round(100 * count / n_words, 3)


def lexical_diversity(words, window=50):
    """Average share of different words in each 50-word stretch (MATTR).
    Using a fixed window keeps long and short texts comparable."""
    if len(words) < window:
        return round(len(set(words)) / len(words), 3)
    shares = [len(set(words[i:i + window])) / window
              for i in range(len(words) - window + 1)]
    return round(statistics.mean(shares), 3)


# ---------------------------------------------------------------- features

def extract(text):
    words = get_words(text)
    n_words = len(words)
    lengths = [len(get_words(s)) for s in get_sentences(text)] or [n_words]
    lines = text.splitlines()

    bullets = sum(1 for ln in lines if re.match(r"\s*([-*\u2022]|\d+[.)])\s+\w", ln))
    headers = sum(1 for ln in lines if re.match(r"\s*#{1,6}\s", ln))
    bold = len(re.findall(r"\*\*[^*]+\*\*", text))
    ai_words = sum(1 for w in words if w.startswith(tuple(AI_WORDS)))
    hedges = sum(1 for w in words if w in HEDGES)
    # Em dash, or "--" typed as one (but not a "---" divider line)
    dashes = len(re.findall("\u2014|(?<!-)--(?!-)", text))

    return {
        "n_words": n_words,
        "n_sentences": len(lengths),
        "sent_len_mean": round(statistics.mean(lengths), 2),
        "sent_len_sd": round(statistics.pstdev(lengths), 2),
        "bullets_per100": per_100(bullets, n_words),
        "headers_per100": per_100(headers, n_words),
        "bold_per100": per_100(bold, n_words),
        "dash_per100": per_100(dashes, n_words),
        "ai_words_per100": per_100(ai_words, n_words),
        "hedges_per100": per_100(hedges, n_words),
        "lexical_diversity": lexical_diversity(words),
    }


# ---------------------------------------------------------------- loading

def load_texts():
    """One dict per text: who wrote it, for which prompt, and the text."""
    texts = []
    with open(PROMPTS, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            texts.append({"prompt_id": row["prompt_id"], "category": row["category"],
                          "model": "human", "gen": 0, "text": row["human_reference"]})
    category = {t["prompt_id"]: t["category"] for t in texts}

    for path in sorted(RESPONSES.glob("*/*/gen_*.json")):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        prompt_id = path.parent.name
        texts.append({"prompt_id": prompt_id, "category": category.get(prompt_id, ""),
                      "model": path.parent.parent.name,
                      "gen": int(path.stem.split("_")[1]), "text": data["text"]})
    return texts


# ---------------------------------------------------------------- main

def main():
    rows = []
    for t in load_texts():
        if not get_words(t["text"]):
            continue  # skip empty responses (e.g. a failed API call)
        features = extract(t["text"])
        rows.append({"prompt_id": t["prompt_id"], "category": t["category"],
                     "model": t["model"], "gen": t["gen"], **features})

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {OUTPUT}")


if __name__ == "__main__":
    main()

"""Rank the words that AI responses use more than human references.

A descriptive analysis for the paper, not a classifier feature. Writes
to results/tables/word_rankings/:
- word_rankings.csv: one long table. Each row is a word in one
  comparison ("ai_vs_human", or one model vs the other four) and one
  category, with its z-score. Kept: words that appear in at least
  MIN_PROMPTS prompts on either side (rarer words can't show a general
  habit, and their scores are unreliable).
- robustness.csv: how stable the top words are across settings

Method: log-odds ratio with an informative Dirichlet prior (Monroe et
al., 2008), which gives each word a z-score for how strongly it leans
toward one side; a background prior keeps rare words from scoring
extreme by luck. Text is measured after strip_extras, stop words are
removed, and only training prompts (data/splits/split.json) are used.

Each prompt counts equally: a prompt's AI word counts are averaged over
its AI answers before comparing. Otherwise a topic word repeated in all
25 AI answers to one prompt (e.g. a company name) would look like an AI
habit.

Known limit: there are only 80 human references per category, so few
words reach strong significance (z > 3). The rankings are stable across
settings but are best read as descriptive. See src/features/README.md.
"""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from extract_features import (EXCLUDE_PROMPTS, REFUSAL, get_words,
                              load_texts, strip_extras)

SPLIT = Path("data/splits/split.json")
STOPWORDS_FILE = Path("data/wordlists/stopwords_en.txt")
OUTPUT_DIR = Path("results/tables/word_rankings")

CATEGORIES = ["qa", "email", "story"]
MODELS = ["chatgpt", "claude", "deepseek", "gemini", "grok"]
PRIOR_SCALE = 0.1      # prior strength, as a share of the total word count
TOP_N = 25             # top words compared in the robustness check
MIN_PROMPTS = 5        # keep a word only if it appears in 5+ prompts


def load_stopwords(path=STOPWORDS_FILE):
    """Read the stop-word list: one word per line, blank lines skipped."""
    with open(path, encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def count_words(train_prompts, stopwords):
    """Count words per (prompt, writer), using training prompts only.

    Returns counts[(prompt_id, model)][gen] -> Counter of words, and the
    category of each prompt. Excluded rows and refusals are left out.
    """
    counts = defaultdict(dict)
    category = {}
    for item in load_texts():
        prompt_id = item["prompt_id"]
        if (prompt_id not in train_prompts or prompt_id in EXCLUDE_PROMPTS
                or REFUSAL.search(item["text"][:250])):
            continue
        text, _, _, _ = strip_extras(item["text"], item["category"])
        words = [w for w in get_words(text) if w not in stopwords]
        counts[(prompt_id, item["model"])][item["gen"]] = Counter(words)
        category[prompt_id] = item["category"]
    return counts, category


def averaged_counts(counts, prompts, models):
    """Word counts for a group of writers, giving each prompt equal weight.

    For each prompt, the group's answers are averaged (e.g. 25 AI answers
    count as one), then the averages are summed over prompts. Also
    returns, for each word, how many prompts it appears in.
    """
    totals = Counter()
    spread = Counter()
    for prompt_id in prompts:
        answers = [c for m in models
                   for c in counts.get((prompt_id, m), {}).values()]
        if not answers:
            continue
        prompt_total = Counter()
        for answer in answers:
            prompt_total.update(answer)
        for word, n in prompt_total.items():
            totals[word] += n / len(answers)
            spread[word] += 1
    return totals, spread


def log_odds_z(group_a, group_b, prior_scale=PRIOR_SCALE):
    """z-score for each word: positive means it leans toward group_a.

    Log-odds ratio with an informative Dirichlet prior (Monroe et al.,
    2008), using both groups' combined counts as the background.
    """
    n_a, n_b = sum(group_a.values()), sum(group_b.values())
    background = group_a + group_b
    n_background = sum(background.values())
    prior_total = prior_scale * n_background
    scores = {}
    for word, count in background.items():
        prior = prior_total * count / n_background
        y_a, y_b = group_a[word], group_b[word]
        log_odds_a = math.log(
            (y_a + prior) / (n_a + prior_total - y_a - prior))
        log_odds_b = math.log(
            (y_b + prior) / (n_b + prior_total - y_b - prior))
        variance = 1 / (y_a + prior) + 1 / (y_b + prior)
        scores[word] = (log_odds_a - log_odds_b) / math.sqrt(variance)
    return scores


def ranking_rows(comparison, category, scores, group_a, group_b,
                 spread_a, spread_b):
    """Rows for one comparison, highest z first, with rates per 1,000
    words. Words in fewer than MIN_PROMPTS prompts on both sides are
    dropped: one-off names and typos can't show a general habit."""
    n_a, n_b = sum(group_a.values()), sum(group_b.values())
    ranked = [w for w in sorted(scores, key=scores.get, reverse=True)
              if max(spread_a[w], spread_b[w]) >= MIN_PROMPTS]
    rows = []
    for word in ranked:
        rows.append([comparison, category, word, round(scores[word], 3),
                     round(1000 * group_a[word] / n_a, 3),
                     round(1000 * group_b[word] / n_b, 3),
                     spread_a[word], spread_b[word]])
    return rows


def top_words(scores, spread, n_prompts, min_share, n=TOP_N):
    """The n highest-scoring words, among words that appear in at least
    min_share of the prompts. Used by the robustness check."""
    kept = [w for w in scores if spread[w] >= min_share * n_prompts]
    return set(sorted(kept, key=scores.get, reverse=True)[:n])


def main():
    """For each category, rank AI vs human words and each model vs the
    other four, run the robustness check, and write both CSV files."""
    with open(SPLIT, encoding="utf-8") as f:
        train_prompts = set(json.load(f)["train"])
    counts, category = count_words(train_prompts, load_stopwords())
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    robustness = []
    all_rows = []

    for cat in CATEGORIES:
        prompts = [p for p in category if category[p] == cat]

        # All AIs combined vs humans
        ai, spread = averaged_counts(counts, prompts, MODELS)
        human, human_spread = averaged_counts(counts, prompts, ["human"])
        scores = log_odds_z(ai, human)
        all_rows += ranking_rows("ai_vs_human", cat, scores, ai, human,
                                 spread, human_spread)
        n_strong = sum(1 for z in scores.values() if z > 3)
        top = sorted(scores, key=scores.get, reverse=True)[:10]
        print(f"{cat}: {len(prompts)} prompts, {n_strong} words with z > 3")
        print(f"  top: {', '.join(top)}")

        # Robustness: overlap of the top words under other settings
        base = top_words(scores, spread, len(prompts), 0)
        for prior_scale in [1, 0.01]:
            other = log_odds_z(ai, human, prior_scale)
            overlap = base & top_words(other, spread, len(prompts), 0)
            robustness.append([cat, f"prior {prior_scale}", len(overlap)])
        for min_share in [0.05, 0.10, 0.20]:
            overlap = base & top_words(scores, spread, len(prompts),
                                       min_share)
            robustness.append([cat, f"spread {min_share:.0%}", len(overlap)])

        # Each model vs the other four
        for model in MODELS:
            others = [m for m in MODELS if m != model]
            one, one_spread = averaged_counts(counts, prompts, [model])
            rest, rest_spread = averaged_counts(counts, prompts, others)
            all_rows += ranking_rows(model, cat, log_odds_z(one, rest),
                                     one, rest, one_spread, rest_spread)

    with open(OUTPUT_DIR / "word_rankings.csv", "w", encoding="utf-8",
              newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["comparison", "category", "word", "z",
                         "rate_per_1k_a", "rate_per_1k_b",
                         "n_prompts_a", "n_prompts_b"])
        writer.writerows(all_rows)

    with open(OUTPUT_DIR / "robustness.csv", "w", encoding="utf-8",
              newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["category", "setting", f"top{TOP_N}_overlap"])
        writer.writerows(robustness)
    print(f"Wrote {len(all_rows)} rows to {OUTPUT_DIR / 'word_rankings.csv'}"
          " and robustness.csv")


if __name__ == "__main__":
    main()

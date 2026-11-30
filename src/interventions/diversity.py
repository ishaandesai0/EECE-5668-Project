"""RQ3: how different are a model's k answers to the same prompt? (mode-collapse check)

For every prompt and model, takes the k generations in data/raw_responses/<model>/<prompt_id>/gen_<k>.json
and measures how much they repeat each other. Two standard measures:

- Self-BLEU (Zhu et al., 2018): score each answer with BLEU against the model's OTHER answers to the same
  prompt, then average. High = the answers share a lot of wording (more collapsed). Range 0-100.
- Distinct-n (Li et al., 2016): pool the k answers, count their n-word sequences, and take
  unique / total. High = more varied wording. Reported for n = 1, 2, 3.

Both are computed per prompt, then averaged per model and category, with 95% intervals that resample prompts
(1,000 resamples, seed 5668), the same as the RQ2 scripts.

Length matters: Distinct-n falls as texts get longer (common words repeat), so a model that writes shorter answers
looks more varied without being so. Each measure is therefore also computed on the first L words of every answer
(columns ending in _L<L>, default L = 50), and mean_words is reported. Compare interventions on the _L columns.

Text is prepared the same way as RQ1 (extract_features.py): subject lines, story titles and closing offers are
removed first, so the scores describe the writing itself. Excluded like RQ1: prompt story-0005 and refusal-like
answers (same rule, first 250 characters). A prompt needs at least 2 remaining answers to be scored.

Humans have one reference per prompt, so there is no human value here.

Usage (repo root):
  python src/interventions/diversity.py                       # the five assistants, all prompts
  python src/interventions/diversity.py --split test          # held-out prompts only (what RQ3 runs on)
  python src/interventions/diversity.py --models claude claude_vs --split test
Writes results/tables/diversity/diversity_by_prompt.csv and diversity_summary.csv.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sacrebleu.metrics import BLEU

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "features"))
import extract_features as ef  # noqa: E402  (run from the repo root: it loads the word lists by relative path)

RESPONSES = Path("data/raw_responses")
SPLIT = Path("data/splits/split.json")
OUT = Path("results/tables/diversity")
ASSISTANTS = ["chatgpt", "claude", "deepseek", "gemini", "grok"]
CATEGORIES = ["qa", "email", "story"]
BOOT = 1000
SEED = 5668

# effective_order: short answers with no 4-word overlap get a small score instead of 0 (standard for sentence BLEU)
BLEU_SCORER = BLEU(effective_order=True)


def load_answers(model, keep_ids):
    """{prompt_id: (category, [cleaned text, ...])} for one model, RQ1 exclusions applied."""
    out = {}
    folder = RESPONSES / model
    if not folder.is_dir():
        sys.exit(f"No folder {folder} (run from the repo root; is the data synced?)")
    for pdir in sorted(p for p in folder.iterdir() if p.is_dir()):
        pid = pdir.name
        if pid in ef.EXCLUDE_PROMPTS or (keep_ids is not None and pid not in keep_ids):
            continue
        texts, category = [], None
        for f in sorted(pdir.glob("gen_*.json")):
            rec = json.loads(f.read_text(encoding="utf-8"))
            category = rec["category"]
            raw = rec.get("text") or ""
            if not raw.strip() or ef.REFUSAL.search(raw[:250]):
                continue
            text = ef.strip_extras(raw, category)[0]
            if ef.get_words(text):
                texts.append(text)
        if category is not None:
            out[pid] = (category, texts)
    return out


def first_words(text, n):
    """The first n words of a text, as plain lowercase words (so every answer is cut at the same length)."""
    return " ".join(ef.get_words(text)[:n])


def self_bleu(texts):
    scores = [BLEU_SCORER.sentence_score(t, texts[:i] + texts[i + 1:]).score for i, t in enumerate(texts)]
    return float(np.mean(scores))


def distinct_n(texts, n):
    grams = Counter()
    for t in texts:
        w = ef.get_words(t)
        grams.update(tuple(w[i:i + n]) for i in range(len(w) - n + 1))
    total = sum(grams.values())
    return len(grams) / total if total else np.nan


def score_prompt(texts, length):
    row = {"k": len(texts), "mean_words": float(np.mean([len(ef.get_words(t)) for t in texts])),
           "self_bleu": self_bleu(texts)}
    for n in (1, 2, 3):
        row[f"distinct_{n}"] = distinct_n(texts, n)
    # same measures on the first `length` words; blank if any answer is shorter than that
    if min(len(ef.get_words(t)) for t in texts) >= length:
        cut = [first_words(t, length) for t in texts]
        row[f"self_bleu_L{length}"] = self_bleu(cut)
        for n in (1, 2, 3):
            row[f"distinct_{n}_L{length}"] = distinct_n(cut, n)
    return row


def boot_ci(values, rng):
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) < 5:
        return (v.mean() if len(v) else np.nan), np.nan, np.nan
    m = v[rng.integers(0, len(v), (BOOT, len(v)))].mean(axis=1)
    return v.mean(), *np.percentile(m, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=ASSISTANTS,
                    help="folders under data/raw_responses (default: the five assistants)")
    ap.add_argument("--split", choices=["all", "train", "test"], default="all",
                    help="which prompts to score (split.json); RQ3 interventions run on 'test'")
    ap.add_argument("--length", type=int, default=50, help="words kept for the length-matched columns (default 50)")
    args = ap.parse_args()

    keep = None
    if args.split != "all":
        keep = set(json.loads(SPLIT.read_text(encoding="utf-8"))[args.split])

    rows, skipped = [], 0
    for model in args.models:
        for pid, (cat, texts) in load_answers(model, keep).items():
            if len(texts) < 2:
                skipped += 1
                continue
            rows.append({"model": model, "category": cat, "prompt_id": pid, **score_prompt(texts, args.length)})
    if not rows:
        sys.exit("Nothing to score.")
    df = pd.DataFrame(rows)

    rng = np.random.default_rng(SEED)
    L = args.length
    metrics = ["mean_words", "self_bleu", "distinct_1", "distinct_2", "distinct_3",
               f"self_bleu_L{L}", f"distinct_1_L{L}", f"distinct_2_L{L}", f"distinct_3_L{L}"]
    summary = []
    for (model, cat), g in df.groupby(["model", "category"]):
        s = {"model": model, "category": cat, "n_prompts": len(g),
             f"n_prompts_L{L}": int(g[f"self_bleu_L{L}"].notna().sum()) if f"self_bleu_L{L}" in g else 0}
        for m in metrics:
            if m not in g:
                continue
            mean, lo, hi = boot_ci(g[m], rng)
            s[m], s[f"{m}_lo"], s[f"{m}_hi"] = mean, lo, hi
        summary.append(s)
    summary = pd.DataFrame(summary)
    summary["category"] = pd.Categorical(summary.category, CATEGORIES, ordered=True)
    summary = summary.sort_values(["category", "model"])

    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "diversity_by_prompt.csv", index=False)
    summary.to_csv(OUT / "diversity_summary.csv", index=False)

    show = ["model", "category", "n_prompts", "mean_words", "self_bleu", "distinct_2",
            f"self_bleu_L{L}", f"distinct_2_L{L}", f"n_prompts_L{L}"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary[[c for c in show if c in summary]].round(3).to_string(index=False))
    print(f"\nPrompts scored: {len(df)}; skipped (fewer than 2 usable answers): {skipped}")
    print(f"Wrote {OUT / 'diversity_by_prompt.csv'} and {OUT / 'diversity_summary.csv'}")


if __name__ == "__main__":
    main()

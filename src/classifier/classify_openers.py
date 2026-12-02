"""RQ1 opener classifier: can you tell which model wrote a story from its first few words alone?

Answers part of the professor's midterm question about the formulaic openings ("The first...", "The last...").
The RQ1 classifier uses whole-text rates (sentence rhythm, dashes, vocabulary, formatting) and never looks at
which words open a text, so the two tests are complementary:
  - if the opener classifier names the model well above chance, the openings are a fingerprint on their own;
  - the RQ1 classifier already names the model without them (story accuracy .92, style_core .76).

Text is prepared as in RQ1 (extract_features.py): subject lines, story titles and closing offers are removed
first, so the "opening" is the first words of the writing itself, lowercased and without punctuation
(extract_features.get_words). Excluded as in RQ1: prompt story-0005 and refusal-like answers.

Classifier: the first N words as a bag of words and word pairs, logistic regression (balanced classes), the five
assistants only, chance = .20. Scored two ways, as in classify.py: train-split prompts -> held-out test prompts
(split.json), and 5-fold prompt-grouped cross-validation over all prompts (steadier). Every answer to a prompt sits
on the same side of the split, so the classifier can never just memorize a prompt.

Also reported, for each model's most common openings (first 2 words): the share of its answers that use it and
how many different prompts those answers come from. An opening spread over many prompts is a model habit; one
concentrated in a few prompts is driven by the prompt.

Usage (repo root):
  python src/classifier/classify_openers.py                          # stories, first 3/5/10 words
  python src/classifier/classify_openers.py --categories story qa email
Writes results/tables/openers/opener_accuracy.csv and top_openers.csv.
"""
import argparse
import json
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "features"))
import extract_features as ef  # noqa: E402  (run from the repo root)

RESPONSES = Path("data/raw_responses")
SPLIT = Path("data/splits/split.json")
OUT = Path("results/tables/openers")
MODELS = ["chatgpt", "claude", "deepseek", "gemini", "grok"]
LENGTHS = [3, 5, 10]
TOP = 5


def load(categories):
    rows = []
    for model in MODELS:
        for path in sorted((RESPONSES / model).glob("*/gen_*.json")):
            rec = json.loads(path.read_text(encoding="utf-8"))
            pid, cat, raw = path.parent.name, rec["category"], rec.get("text") or ""
            if cat not in categories or pid in ef.EXCLUDE_PROMPTS or ef.REFUSAL.search(raw[:250]):
                continue
            words = ef.get_words(ef.strip_extras(raw, cat)[0])
            if words:
                rows.append({"model": model, "category": cat, "prompt_id": pid, "words": words})
    if not rows:
        sys.exit("No answers found (run from the repo root; are the raw responses in data/raw_responses?)")
    return pd.DataFrame(rows)


def pipeline():
    return make_pipeline(CountVectorizer(ngram_range=(1, 2), token_pattern=r"\S+", lowercase=False),
                         LogisticRegression(max_iter=3000, class_weight="balanced"))


def accuracy(d, n, train_ids, test_ids):
    x = d.words.map(lambda w: " ".join(w[:n]))
    tr, te = d.prompt_id.isin(train_ids), d.prompt_id.isin(test_ids)
    test_acc = accuracy_score(d.model[te], pipeline().fit(x[tr], d.model[tr]).predict(x[te]))
    cv = []
    for a, b in GroupKFold(n_splits=5).split(d, groups=d.prompt_id):
        cv.append(accuracy_score(d.model.iloc[b], pipeline().fit(x.iloc[a], d.model.iloc[a]).predict(x.iloc[b])))
    return test_acc, float(np.mean(cv)), float(np.std(cv))


def top_openers(d, cat):
    out = []
    for model, g in d.groupby("model"):
        first2 = g.words.map(lambda w: " ".join(w[:2]))
        for opener, count in Counter(first2).most_common(TOP):
            prompts = g.prompt_id[first2 == opener]
            out.append({"category": cat, "model": model, "opener": opener, "answers": count,
                        "share_of_answers": round(count / len(g), 3), "n_prompts": prompts.nunique(),
                        "prompts_in_category": g.prompt_id.nunique()})
    return out


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--categories", nargs="+", choices=["story", "qa", "email"], default=["story"])
    args = ap.parse_args()
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    df = load(args.categories)

    acc_rows, opener_rows = [], []
    for cat in args.categories:
        d = df[df.category == cat].reset_index(drop=True)
        print(f"\n================ {cat} ================ ({len(d)} answers, {d.prompt_id.nunique()} prompts; chance .20)")
        for n in LENGTHS:
            test_acc, cv_mean, cv_sd = accuracy(d, n, set(split["train"]), set(split["test"]))
            acc_rows.append({"category": cat, "first_n_words": n, "test_accuracy": round(test_acc, 3),
                             "cv_accuracy_mean": round(cv_mean, 3), "cv_accuracy_sd": round(cv_sd, 3)})
            print(f"  first {n:>2} words: held-out accuracy {test_acc:.2f}, 5-fold CV {cv_mean:.2f} (sd {cv_sd:.2f})")
        rows = top_openers(d, cat)
        opener_rows += rows
        t = pd.DataFrame(rows)
        t = t[t.groupby("model").answers.rank(method="first", ascending=False) <= 3]
        t["share"] = t.share_of_answers.map(lambda x: f"{x:.0%}")
        t["from prompts"] = t.n_prompts.astype(str) + " of " + t.prompts_in_category.astype(str)
        print("\n  most common openings (first 2 words):")
        print(t[["model", "opener", "share", "from prompts"]].to_string(index=False))

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(acc_rows).to_csv(OUT / "opener_accuracy.csv", index=False)
    pd.DataFrame(opener_rows).to_csv(OUT / "top_openers.csv", index=False)
    print(f"\nsaved {OUT / 'opener_accuracy.csv'} and {OUT / 'top_openers.csv'}")


if __name__ == "__main__":
    main()

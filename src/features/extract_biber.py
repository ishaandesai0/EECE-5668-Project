"""Grammatical (Biber) features for every text, via spaCy + pybiber.

Separate from extract_features.py because parsing is slow (about 20-45 min
for all texts). Uses the same texts and the same framing removal, so rows
match features.csv on prompt_id, model and gen.
"""
import argparse
import re
import time
from pathlib import Path

import polars as pl
import pybiber as pb
import spacy

from extract_features import get_words, load_texts, strip_extras

OUTPUT = Path("results/tables/biber_features.csv")
OUTPUT_OLMO = Path("results/tables/biber_features_olmo.csv")
LIMIT = None  # set to 1 to test on every 156th text; None runs all texts

# pybiber counts per 1,000 tokens; we divide by 10 to get per 100 tokens.
# f_44 is an average word length, not a count, so it stays as is.
NOT_RATES = {"f_44_mean_word_length"}
# pybiber's type-token ratio falls back to plain TTR on short texts;
# lexical_diversity (MATTR, window 25) in features.csv already covers it.
DROP = {"f_43_type_token"}

TABLE_LINE = re.compile(r"^\s*\|.*\|\s*$", re.M)
LINE_MARKUP = re.compile(r"^\s*(#{1,6}\s+|[-*+\u2022]\s+|\d+[.)]\s+|>\s*)", re.M)
BOLD_MARKUP = re.compile(r"\*\*|__")


def plain_text(text):
    """Remove markdown symbols so spaCy sees plain sentences; keep the words."""
    text = TABLE_LINE.sub("", text)
    text = LINE_MARKUP.sub("", text)
    return BOLD_MARKUP.sub("", text)


def build_corpus(olmo_only=False):
    """One row per text: an ID that encodes who wrote it, and plain text.
    olmo_only=True keeps only the OLMo answers (RQ2); False keeps only
    the human and assistant texts (RQ1)."""
    rows = []
    for item in load_texts():
        is_olmo = item["model"].startswith("olmo2_")
        if is_olmo != olmo_only:
            continue
        text, _, _, _ = strip_extras(item["text"], item["category"])
        text = plain_text(text)
        if not get_words(text):
            continue
        doc_id = f'{item["prompt_id"]}|{item["model"]}|{item["gen"]}'
        rows.append({"doc_id": doc_id, "text": text})
    return pl.DataFrame(rows[::156] if LIMIT else rows)


def main():
    parser = argparse.ArgumentParser(description="Biber grammatical features via spaCy + pybiber.")
    parser.add_argument("--olmo", action="store_true",
                        help="parse only the OLMo answers into biber_features_olmo.csv")
    args = parser.parse_args()
    output = OUTPUT_OLMO if args.olmo else OUTPUT

    corpus = build_corpus(olmo_only=args.olmo)
    print(f"Parsing {len(corpus)} texts...")
    nlp = spacy.load("en_core_web_sm")

    start = time.time()
    tokens = pb.CorpusProcessor().process_corpus(corpus, nlp)
    features = pb.biber(tokens)
    print(f"Done in {(time.time() - start) / 60:.1f} min")

    features = features.drop([c for c in DROP if c in features.columns])
    rates = [c for c in features.columns if c != "doc_id" and c not in NOT_RATES]
    features = features.with_columns([(pl.col(c) / 10).round(3) for c in rates])

    parts = pl.col("doc_id").str.split("|")
    features = features.with_columns(
        parts.list.get(0).alias("prompt_id"),
        parts.list.get(1).alias("model"),
        parts.list.get(2).cast(pl.Int64).alias("gen"),
    ).drop("doc_id")
    first = ["prompt_id", "model", "gen"]
    features = features.select(first + [c for c in features.columns if c not in first])

    features.write_csv(output)
    print(f"Wrote {len(features)} rows, {len(features.columns) - 3} features to {output}")


if __name__ == "__main__":
    main()
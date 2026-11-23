"""RQ2 grammar trace: which Biber grammatical features change at which OLMo 2 training stage.

Same design as stage_trace.py (Cohen's d, bootstrap intervals over prompts), applied to
the 66 Biber features in biber_features_olmo.csv. Run from the repo root:
    python src/olmo_tracing/stage_grammar.py --size 7b
"""
import argparse
from pathlib import Path

import pandas as pd

from stage_trace import CATS, KEYS, SHORT, STAGES, load_meta, select_size

BIBER = Path("results/tables/biber_features_olmo.csv")
FEATURES = Path("results/tables/features.csv")


def load_data(size):
    """One row per usable OLMo answer: grammar features plus category, exclude and truncated."""
    biber = select_size(pd.read_csv(BIBER), size)
    info = select_size(pd.read_csv(FEATURES), size)[KEYS + ["category", "exclude"]]
    meta = select_size(load_meta(), size)[KEYS + ["truncated"]]

    d = biber.merge(info, on=KEYS, how="left").merge(meta, on=KEYS, how="left")
    d = d[d.model.isin(STAGES) & (d.exclude == 0)]
    return d


def main():
    parser = argparse.ArgumentParser(description="RQ2 grammar trace across OLMo 2 stages.")
    parser.add_argument("--size", default="7b", choices=["1b", "7b", "13b"],
                        help="OLMo 2 size to analyse (default 7b)")
    args = parser.parse_args()

    d = load_data(args.size)
    print(f"{args.size}: {len(d)} usable answers")
    pd.set_option("display.width", 120)
    print(d.groupby(["category", "model"]).size().unstack().reindex(columns=STAGES).rename(columns=SHORT))


if __name__ == "__main__":
    main()
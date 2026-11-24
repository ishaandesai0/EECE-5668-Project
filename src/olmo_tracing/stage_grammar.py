"""RQ2 grammar trace: which Biber grammatical features change at which OLMo 2 training stage.

Same design as stage_trace.py (Cohen's d, bootstrap intervals over prompts), applied to
the 66 Biber features in biber_features_olmo.csv. Run from the repo root:
    python src/olmo_tracing/stage_grammar.py --size 7b
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from stage_trace import CATS, KEYS, SEED, SHORT, STAGES, boot_d, load_meta, select_size

BIBER = Path("results/tables/biber_features_olmo.csv")
FEATURES = Path("results/tables/features.csv")

# Chosen before looking at OLMo results: the RQ1 grammar fingerprints (midterm report)
# plus the features Reinhart et al. (2025) found most overused by instruction-tuned models.
FOCUS = [
    "f_25_present_participle",      # -ing clauses
    "f_14_nominalizations",
    "f_19_be_main_verb",
    "f_40_adj_attr",
    "f_01_past_tense",
    "f_03_present_tense",
    "f_44_mean_word_length",
    "f_49_emphatics",
    "f_10_demonstrative_pronoun",
    "f_51_demonstratives",
    "f_07_second_person_pronouns",
]

STEPS = [(STAGES[0], STAGES[1]), (STAGES[1], STAGES[2]), (STAGES[2], STAGES[3])]
STEP_NAMES = [f"{SHORT[a]}->{SHORT[b]}" for a, b in STEPS]


def load_data(size):
    """One row per usable OLMo answer: grammar features plus category, exclude and truncated."""
    biber = select_size(pd.read_csv(BIBER), size)
    info = select_size(pd.read_csv(FEATURES), size)[KEYS + ["category", "exclude"]]
    meta = select_size(load_meta(), size)[KEYS + ["truncated"]]

    d = biber.merge(info, on=KEYS, how="left").merge(meta, on=KEYS, how="left")
    d = d[d.model.isin(STAGES) & (d.exclude == 0)]
    return d


def grammar_columns(d):
    """The 66 Biber feature columns (they all start with f_)."""
    return [c for c in d.columns if c.startswith("f_")]


def effect_sizes(d):
    """Cohen's d (later stage minus earlier) with a 95% bootstrap interval over prompts,
    for every category, stage transition and grammar feature."""
    rng = np.random.default_rng(SEED)
    rows = []
    for cat in CATS:
        c = d[d.category == cat]
        for a, b in STEPS:
            for feat in grammar_columns(d):
                r = boot_d(c, a, b, feat, rng)
                if r is None:
                    continue
                rows.append({"category": cat, "transition": f"{SHORT[a]}->{SHORT[b]}",
                             "feature": feat, "d": r[0], "lo": r[1], "hi": r[2],
                             "focus": feat in FOCUS})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="RQ2 grammar trace across OLMo 2 stages.")
    parser.add_argument("--size", default="7b", choices=["1b", "7b", "13b"],
                        help="OLMo 2 size to analyse (default 7b)")
    args = parser.parse_args()
    pd.set_option("display.width", 120)
    pd.set_option("display.max_columns", None)

    d = load_data(args.size)
    print(f"{args.size}: {len(d)} usable answers")
    print(d.groupby(["category", "model"]).size().unstack().reindex(columns=STAGES).rename(columns=SHORT))

    effects = effect_sizes(d)
    focus = effects[effects.focus]
    print("\nFocus features: Cohen's d by stage transition")
    print(focus.pivot_table(index=["category", "feature"], columns="transition", values="d")
          .reindex(columns=STEP_NAMES).round(2))


if __name__ == "__main__":
    main()
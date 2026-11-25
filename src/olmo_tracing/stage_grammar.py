"""RQ2 grammar trace: which Biber grammatical features change at which OLMo 2 training stage.

Same design as stage_trace.py (Cohen's d, bootstrap intervals over prompts), applied to
the 66 Biber features in biber_features_olmo.csv. Run from the repo root:
    python src/olmo_tracing/stage_grammar.py --size 7b
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, wilcoxon

from stage_trace import CATS, KEYS, SEED, SHORT, STAGES, boot_d, load_meta, select_size

BIBER = Path("results/tables/biber_features_olmo.csv")
FEATURES = Path("results/tables/features.csv")
OUT = Path("results/tables/olmo_trace/grammar")
ALPHA = 0.05  # false discovery rate for the Benjamini-Hochberg correction
LENGTH_TOL = 0.3  # length-matched check: the two stages' answers within 30% of each other (as in RQ1)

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
    info = select_size(pd.read_csv(FEATURES), size)[KEYS + ["category", "exclude", "n_words"]]
    meta = select_size(load_meta(), size)[KEYS + ["truncated"]]

    d = biber.merge(info, on=KEYS, how="left").merge(meta, on=KEYS, how="left")
    d = d[d.model.isin(STAGES) & (d.exclude == 0)].copy()
    d["truncated"] = d.truncated.fillna(False).astype(bool)
    return d


def grammar_columns(d):
    """The 66 Biber feature columns (they all start with f_)."""
    return [c for c in d.columns if c.startswith("f_")]


def paired_p(c, a, b, feat):
    """Wilcoxon signed-rank p-value comparing stage a and stage b on the same prompts.
    Each prompt's answers are averaged first, so a prompt counts once per stage."""
    pa = c[c.model == a].groupby("prompt_id")[feat].mean()
    pb = c[c.model == b].groupby("prompt_id")[feat].mean()
    pair = pd.concat([pa, pb], axis=1, join="inner").dropna()
    diff = pair.iloc[:, 1] - pair.iloc[:, 0]
    if len(pair) < 5 or (diff != 0).sum() == 0:
        return 1.0
    return float(wilcoxon(pair.iloc[:, 0], pair.iloc[:, 1]).pvalue)


def effect_sizes(d):
    """Cohen's d (later stage minus earlier) with a 95% bootstrap interval over prompts, a paired
    Wilcoxon p-value, and a Benjamini-Hochberg q-value, for every category, stage transition and
    grammar feature."""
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
                             "p": paired_p(c, a, b, feat), "focus": feat in FOCUS})
    effects = pd.DataFrame(rows)
    effects["q"] = false_discovery_control(effects.p)
    effects["significant"] = effects.q < ALPHA
    return effects


def fmt(row):
    """d and its interval as text, with * when it survives the correction."""
    star = "*" if row.significant else ""
    return f"{row.d:+.2f} [{row.lo:+.2f}, {row.hi:+.2f}]{star}"


def n_pairs(frame, a, b):
    """Number of prompts that have answers from both stages."""
    return len(set(frame[frame.model == a].prompt_id) & set(frame[frame.model == b].prompt_id))


def length_matched(c, a, b):
    """Answers from stages a and b, keeping only prompts where the two stages wrote a similar
    amount (mean words per prompt within LENGTH_TOL of each other)."""
    la = c[c.model == a].groupby("prompt_id").n_words.mean()
    lb = c[c.model == b].groupby("prompt_id").n_words.mean()
    ratio = (lb / la).dropna()
    keep = ratio[(ratio >= 1 - LENGTH_TOL) & (ratio <= 1 + LENGTH_TOL)].index
    return c[c.model.isin([a, b]) & c.prompt_id.isin(keep)]


def robustness(d):
    """Cohen's d for the focus features under three views: all answers, length-matched prompts,
    and only answers that ended naturally (not cut off at the token cap)."""
    rng = np.random.default_rng(SEED)
    rows = []
    for cat in CATS:
        c = d[d.category == cat]
        for a, b in STEPS:
            views = {"all": c, "length-matched": length_matched(c, a, b), "ended naturally": c[~c.truncated]}
            for view, frame in views.items():
                for feat in FOCUS:
                    r = boot_d(frame, a, b, feat, rng)
                    if r is None:
                        continue
                    rows.append({"category": cat, "transition": f"{SHORT[a]}->{SHORT[b]}", "view": view,
                                 "feature": feat, "d": r[0], "lo": r[1], "hi": r[2],
                                 "prompts": n_pairs(frame, a, b)})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="RQ2 grammar trace across OLMo 2 stages.")
    parser.add_argument("--size", default="7b", choices=["1b", "7b", "13b"],
                        help="OLMo 2 size to analyse (default 7b)")
    args = parser.parse_args()
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", None)

    d = load_data(args.size)
    print(f"{args.size}: {len(d)} usable answers")
    print(d.groupby(["category", "model"]).size().unstack().reindex(columns=STAGES).rename(columns=SHORT))

    effects = effect_sizes(d)
    OUT.mkdir(parents=True, exist_ok=True)
    effects.to_csv(OUT / f"grammar_effects_{args.size}.csv", index=False)

    focus = effects[effects.focus].copy()
    focus["cell"] = focus.apply(fmt, axis=1)
    print("\nFocus features: Cohen's d [95% interval], * = survives Benjamini-Hochberg (q < 0.05)")
    print(focus.pivot_table(index=["category", "feature"], columns="transition", values="cell",
                            aggfunc="first").reindex(columns=STEP_NAMES))

    tested = effects.groupby(["category", "transition"]).size().unstack().reindex(columns=STEP_NAMES)
    found = effects[effects.significant].groupby(["category", "transition"]).size().unstack()
    found = found.reindex(index=tested.index, columns=STEP_NAMES).fillna(0).astype(int)
    print(f"\nAll features: number that survive the correction (out of {int(tested.max().max())} tested)")
    print(found)

    robust = robustness(d)
    robust.to_csv(OUT / f"grammar_robustness_{args.size}.csv", index=False)
    robust["cell"] = robust.apply(lambda r: f"{r.d:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]", axis=1)
    step = robust[robust.transition == "SFT->DPO"]
    views = ["all", "length-matched", "ended naturally"]
    print("\nRobustness, SFT->DPO: Cohen's d [95% interval] under each view")
    print(step.pivot_table(index=["category", "feature"], columns="view", values="cell",
                           aggfunc="first").reindex(columns=views))
    print("\nPrompts in each view, SFT->DPO")
    print(step.groupby(["category", "view"]).prompts.first().unstack().reindex(columns=views))


if __name__ == "__main__":
    main()
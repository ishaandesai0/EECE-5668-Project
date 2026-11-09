"""Does grammar add a fingerprint beyond the existing style features?

Joins features.csv with biber_features.csv (extract_biber.py) and reruns two of
classify.py's analyses with the Biber grammatical features added:
  A. which model wrote it, per category and pooled (held-out test accuracy and
     5-fold cross-validated accuracy, chance = 0.20), plus each model's most
     typical grammar features
  B. human vs AI (prompt-grouped 5-fold CV AUC, 0.5 = indistinguishable), plus
     the grammar features that differ most between AI and human text
     (Cohen's d: difference in means, in pooled standard deviations)

Separate from classify.py because:
  - it needs biber_features.csv, which takes about 25 minutes to generate;
    classify.py keeps working for anyone who hasn't run extract_biber.py
  - classify.py produces the midterm report's numbers; this script tests what
    grammar adds on top, without changing them
  - it imports classify.py's pipeline, split and cross-validation, so its
    numbers are directly comparable

Usage (repo root):  python src/classifier/classify_grammar.py
"""
import json
import re
import warnings

import numpy as np
import pandas as pd

from classify import (CATEGORIES, MODELS, PUNCT, RHYTHM, VOCAB, cv_auc,
                      fingerprints, human_cols, source_model)

FEATURES = "results/tables/features.csv"
BIBER = "results/tables/biber_features.csv"
SPLIT = "data/splits/split.json"
KEYS = ["prompt_id", "model", "gen"]

# Plain-English names for Biber features whose pybiber names are abbreviated.
# Any feature not listed is shown as its pybiber name without the "f_NN_" prefix.
PLAIN_NAMES = {
    "pronoun_it": "'it'",
    "proverb_do": "'do' standing in for a verb",
    "nominalizations": "nominalizations (-tion, -ment)",
    "agentless_passives": "passives without 'by'",
    "by_passives": "passives with 'by'",
    "be_main_verb": "'be' as main verb (she was tired)",
    "existential_there": "'there is/are'",
    "that_verb_comp": "'that' after verbs (I think that...)",
    "that_adj_comp": "'that' after adjectives (glad that...)",
    "wh_clause": "wh- clauses (I know what...)",
    "present_participle": "-ing clauses (Turning, she...)",
    "past_participle": "-ed clauses (Built in 1900, the...)",
    "past_participle_whiz": "reduced -ed relatives (the house built...)",
    "present_participle_whiz": "reduced -ing relatives (the man sitting...)",
    "that_subj": "'that' relatives, subject (the man that left)",
    "that_obj": "'that' relatives, object (the book that I read)",
    "wh_subj": "wh- relatives, subject (the man who left)",
    "wh_obj": "wh- relatives, object (the man whom I met)",
    "pied_piping": "preposition + relative (the room in which...)",
    "sentence_relatives": "sentence relatives (..., which is odd)",
    "other_adv_sub": "other adverbial clauses (since, while...)",
    "adj_attr": "adjectives before nouns (a quiet room)",
    "adj_pred": "adjectives after verbs (the room was quiet)",
    "mean_word_length": "average word length (letters)",
    "conjuncts": "linking adverbs (however, thus)",
    "downtoners": "downtoners (barely, slightly)",
    "amplifiers": "amplifiers (very, totally)",
    "emphatics": "emphatics (really, just, so)",
    "discourse_particles": "discourse particles (well, anyway)",
    "modal_possibility": "can / could / may / might",
    "modal_necessity": "must / should / have to",
    "modal_predictive": "will / would / shall",
    "verb_public": "speech verbs (say, explain)",
    "verb_private": "thinking verbs (think, feel)",
    "verb_suasive": "persuasion verbs (suggest, insist)",
    "verb_seem": "seem / appear",
    "that_deletion": "dropped 'that' (I think it's...)",
    "stranded_preposition": "stranded prepositions (who to talk to)",
    "split_infinitive": "split infinitives (to boldly go)",
    "split_auxiliary": "split auxiliaries (have often said)",
    "phrasal_coordination": "'and' joining words or phrases",
    "clausal_coordination": "'and' joining clauses",
    "neg_synthetic": "'no' / 'neither' negation",
    "neg_analytic": "'not' negation",
}


def plain(feature):
    """f_67_neg_analytic -> 'not' negation; f_01_past_tense -> past tense."""
    short = re.sub(r"^f_\d+_", "", feature)
    return PLAIN_NAMES.get(short, short.replace("_", " "))


def load():
    """Style and grammar features in one table, analysis rows only."""
    df = pd.read_csv(FEATURES)
    biber = pd.read_csv(BIBER)
    merged = df.merge(biber, on=KEYS, how="inner")
    print(f"{len(df)} feature rows, {len(biber)} grammar rows, {len(merged)} matched")
    keep = ((merged.exclude == 0) & (merged.n_words > 0)
            & merged.model.isin(MODELS + ["human"]))
    grammar = [c for c in biber.columns if c.startswith("f_")]
    return merged[keep].reset_index(drop=True), grammar


def cohens_d(ai, human):
    """Difference in means (AI minus human), in pooled standard deviations."""
    a, h = ai.dropna(), human.dropna()
    pooled = np.sqrt(((len(a) - 1) * a.var() + (len(h) - 1) * h.var())
                     / max(len(a) + len(h) - 2, 1))
    return (a.mean() - h.mean()) / pooled if pooled > 0 else np.nan


def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    df, grammar = load()
    split = json.load(open(SPLIT, encoding="utf-8"))
    train_ids, test_ids = set(split["train"]), set(split["test"])

    style = RHYTHM + PUNCT + VOCAB  # classify.py's "style_core" set
    sets = {"rhythm, dashes, vocabulary": style,
            "grammar only": grammar,
            "rhythm, dashes, vocabulary + grammar": style + grammar}

    # A. Which model wrote it?
    rows, prints = [], []
    for name, cols in sets.items():
        for cat in CATEGORIES + ["pooled"]:
            pipe, used, _, _, _ = source_model(df, cat, cols, train_ids, test_ids, rows)
            rows[-1]["features"] = name
            if name == "grammar only" and cat != "pooled":
                prints += fingerprints(pipe, used, cat, name)
    a = pd.DataFrame(rows)
    print("\nA. Which model wrote it? (share guessed right; 0.20 = guessing)")
    for label, value in (("held-out test prompts", "test_accuracy"),
                         ("5-fold cross-validation", "cv_accuracy_mean")):
        table = a.pivot(index="features", columns="category", values=value)
        print(f"\n  {label}")
        print(table.reindex(index=list(sets), columns=CATEGORIES + ["pooled"]).to_string())

    print("\nGrammar features most typical of each model (weight; higher = more typical)")
    for (cat, model), g in pd.DataFrame(prints).groupby(["category", "model"]):
        print(f"  {cat:5} {model:9} "
              + "; ".join(f"{plain(r.feature)} ({r.std_coef:+.2f})" for r in g.itertuples()))

    # B. Human vs AI
    results, gaps = {}, []
    for cat in CATEGORIES:
        d = df[df.category == cat].copy()
        d["is_ai"] = (d.model != "human").astype(int)
        base = human_cols(cat)
        results[cat] = {"style features": cv_auc(d, base),
                        "grammar only": cv_auc(d, grammar),
                        "style features + grammar": cv_auc(d, base + grammar)}
        ai, human = d[d.is_ai == 1], d[d.is_ai == 0]
        for c in grammar:
            gaps.append({"category": cat, "feature": c,
                         "human_mean": round(human[c].mean(), 2),
                         "ai_mean": round(ai[c].mean(), 2),
                         "d": round(cohens_d(ai[c], human[c]), 2)})
    print("\nB. Human vs AI: how well each feature set tells them apart "
          "(0.5 = can't tell, 1.0 = perfectly)")
    print(pd.DataFrame(results).round(3).to_string())

    print("\nBiggest AI-vs-human grammar differences "
          "(d = gap in standard deviations; + = more in AI text; "
          "rates per 100 tokens: human -> AI)")
    gaps = pd.DataFrame(gaps)
    for cat in CATEGORIES:
        g = gaps[gaps.category == cat]
        top = g.reindex(g.d.abs().sort_values(ascending=False).index).head(8)
        print(f"\n  {cat}")
        for r in top.itertuples():
            print(f"    {plain(r.feature):45} d={r.d:+.2f}  ({r.human_mean} -> {r.ai_mean})")


if __name__ == "__main__":
    main()
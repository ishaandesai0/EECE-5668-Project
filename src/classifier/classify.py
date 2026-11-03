"""RQ1 classifiers: which model wrote it, and what separates AI from human writing.

Reads results/tables/features.csv (extract_features.py) and data/splits/split.json
(make_split.py: train/test lists of PROMPT ids, so no prompt is ever in both). Rows with
exclude == 1 and the OLMo checkpoints (olmo2_*, RQ2) are dropped. Writes CSVs to
results/tables/classifier/ and prints a report.

A. Source model (AI texts only, 5 classes, chance 20%), per category, trained on the train
   prompts and scored on the held-out test prompts, plus 5-fold prompt-grouped cross-validation
   over all prompts (steadier: the test split has only 20 prompts per category). Feature sets:
     all              every feature
     no_typography    drops curly_quote_share / double_space_per100 (may be rendering habits)
     style_core       only sentence rhythm, dashes and vocabulary (no length, formatting,
                      framing flags, placeholders or typography)
     typography_only  just the two typography features (how much do they carry alone?)
   Also: confusion matrix for no_typography, and each model's top features ("fingerprint")
   for no_typography and style_core.
B. Human vs AI (one human text per prompt vs the AI texts), per category, using ONLY features a
   human reference can show: no typography, framing, placeholders, length or true em dash
   (humans typed " - " or "--" on plain keyboards; em dash is reported separately as
   cv_auc_with_emdash); formatting only for stories (human qa/email lost their line breaks).
   Reported as AUC (0.5 = indistinguishable), overall and for each model vs human, plus
   univariate effect sizes (Cohen's d) for the "shared voice", and a length-matched check
   (AI texts within +-30% of the human text's length).

Usage (repo root):  python src/classifier/classify.py [--features ...] [--split ...]
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = Path("results/tables/features.csv")
SPLIT = Path("data/splits/split.json")
OUT_DIR = Path("results/tables/classifier")
MODELS = ["chatgpt", "claude", "deepseek", "gemini", "grok"]
CATEGORIES = ["qa", "email", "story"]

LENGTH = ["n_words", "n_sentences"]
RHYTHM = ["sent_len_mean", "sent_len_sd"]
FORMAT = ["bullets_per100", "headers_per100", "bold_per100", "tables"]
FRAMING = ["has_subject_line", "has_title", "has_postscript"]
PLACEHOLDER = ["placeholders_per100"]
PUNCT = ["emdash_per100", "dash_per100"]
VOCAB = ["juzek_words_per100", "kobak_style_per100", "hedges_per100", "lexical_diversity"]
TYPO = ["curly_quote_share", "double_space_per100"]

ALL = LENGTH + RHYTHM + FORMAT + FRAMING + PLACEHOLDER + PUNCT + VOCAB + TYPO
FEATURE_SETS = {
    "all": ALL,
    "no_typography": [c for c in ALL if c not in TYPO],
    "style_core": RHYTHM + PUNCT + VOCAB,
    "typography_only": TYPO,
}


def pipeline():
    # median-impute blanks (short-text MATTR, no-quote texts), standardize, L2 logistic regression
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=3000, class_weight="balanced"))


def usable(df, cols):
    """Columns that exist and are not entirely blank in df."""
    return [c for c in cols if c in df.columns and df[c].notna().any()]


def cv_folds(df, n=5):
    return list(GroupKFold(n_splits=n).split(df, groups=df["prompt_id"]))


# ------------------------------------------------------------------ A. which model wrote it
def source_model(df, cat, cols, train_ids, test_ids, rows, show=False):
    d = df[(df.category == cat) & df.model.isin(MODELS)] if cat != "pooled" else df[df.model.isin(MODELS)]
    cols = usable(d, cols)
    if cat == "pooled":                                   # let the model know the category
        d = pd.concat([d, pd.get_dummies(d.category, prefix="cat", dtype=float)], axis=1)
        cols = cols + [c for c in d.columns if c.startswith("cat_")]
    tr, te = d[d.prompt_id.isin(train_ids)], d[d.prompt_id.isin(test_ids)]
    pipe = pipeline().fit(tr[cols], tr.model)
    pred = pipe.predict(te[cols])
    accs = []
    for a, b in cv_folds(d):
        p = pipeline().fit(d.iloc[a][cols], d.iloc[a].model)
        accs.append(accuracy_score(d.iloc[b].model, p.predict(d.iloc[b][cols])))
    row = {"category": cat, "features": None, "n_features": len(cols), "n_train": len(tr), "n_test": len(te),
           "test_accuracy": round(accuracy_score(te.model, pred), 3),
           "test_macro_f1": round(f1_score(te.model, pred, average="macro"), 3),
           "cv_accuracy_mean": round(float(np.mean(accs)), 3), "cv_accuracy_sd": round(float(np.std(accs)), 3)}
    rows.append(row)
    return pipe, cols, te, pred, row


def fingerprints(pipe, cols, cat, setname, top=5):
    lr = pipe[-1]
    out = []
    for cls, coef in zip(lr.classes_, lr.coef_):
        for j in np.argsort(-coef)[:top]:
            out.append({"features": setname, "category": cat, "model": cls, "feature": cols[j], "std_coef": round(float(coef[j]), 3)})
    return out


# ------------------------------------------------------------------ B. human vs AI
def human_cols(cat, with_length=False):
    cols = RHYTHM + ["dash_per100"] + VOCAB + (FORMAT if cat == "story" else [])
    return cols + (LENGTH if with_length else [])


def cv_auc(d, cols):
    """Pooled out-of-fold AUC (AI = 1) with prompt-grouped folds."""
    cols = usable(d, cols)
    scores = pd.Series(index=d.index, dtype=float)
    for a, b in cv_folds(d):
        scores.iloc[b] = pipeline().fit(d.iloc[a][cols], d.iloc[a].is_ai).predict_proba(d.iloc[b][cols])[:, 1]
    return roc_auc_score(d.is_ai, scores)


def human_vs_ai(df, cat, train_ids, test_ids, rows, shared, matched):
    d = df[(df.category == cat) & (df.model.isin(MODELS) | (df.model == "human"))].copy()
    d["is_ai"] = (d.model != "human").astype(int)
    cols = usable(d, human_cols(cat))
    tr, te = d[d.prompt_id.isin(train_ids)], d[d.prompt_id.isin(test_ids)]
    pipe = pipeline().fit(tr[cols], tr.is_ai)
    base = {"category": cat, "n_human": int((d.is_ai == 0).sum()), "n_ai": int(d.is_ai.sum())}
    if te.is_ai.nunique() == 2:
        prob = pipe.predict_proba(te[cols])[:, 1]
        base["test_auc"] = round(roc_auc_score(te.is_ai, prob), 3)
        base["test_balanced_acc"] = round(balanced_accuracy_score(te.is_ai, prob > 0.5), 3)
    base["cv_auc"] = round(cv_auc(d, cols), 3)
    base["cv_auc_with_length"] = round(cv_auc(d, human_cols(cat, with_length=True)), 3)
    base["cv_auc_with_emdash"] = round(cv_auc(d, human_cols(cat) + ["emdash_per100"]), 3)
    rows.append({**base, "versus": "all five models"})
    for m in MODELS:                                       # which model is closest to human?
        dm = d[(d.model == m) | (d.model == "human")]
        rows.append({"category": cat, "versus": m, "n_human": int((dm.is_ai == 0).sum()),
                     "n_ai": int(dm.is_ai.sum()), "cv_auc": round(cv_auc(dm, cols), 3)})
    # univariate effect sizes: how far AI text sits from human text, in pooled standard deviations
    hum, ai = d[d.is_ai == 0], d[d.is_ai == 1]
    for c in cols:
        a, h = ai[c].dropna(), hum[c].dropna()
        pooled = np.sqrt(((len(a) - 1) * a.var() + (len(h) - 1) * h.var()) / max(len(a) + len(h) - 2, 1))
        shared.append({"category": cat, "feature": c, "human_mean": round(h.mean(), 3), "ai_mean": round(a.mean(), 3),
                       "cohens_d": round((a.mean() - h.mean()) / pooled, 2) if pooled > 0 else np.nan})
    # length-matched: keep AI texts within +-30% of the human text for the same prompt
    hlen = hum.set_index("prompt_id").n_words
    ai = ai.assign(ratio=ai.n_words / ai.prompt_id.map(hlen))
    keep = ai[(ai.ratio >= 0.7) & (ai.ratio <= 1.3)]
    dm = pd.concat([hum, keep])
    kept = {m: f"{(keep.model == m).sum()}/{(ai.model == m).sum()}" for m in MODELS}
    if keep.model.nunique() >= 1 and dm.prompt_id.nunique() > 10:
        matched.append({"category": cat, "ai_kept": f"{len(keep)}/{len(ai)}", "kept_by_model": json.dumps(kept),
                        "cv_auc_length_matched": round(cv_auc(dm, human_cols(cat)), 3),
                        "cv_auc_all": base["cv_auc"]})


MEAN_COLS = ["n_words", "sent_len_mean", "sent_len_sd", "emdash_per100", "dash_per100", "hedges_per100",
             "kobak_style_per100", "juzek_words_per100", "lexical_diversity", "bullets_per100", "bold_per100",
             "placeholders_per100", "has_subject_line", "has_title", "has_postscript", "curly_quote_share",
             "double_space_per100"]


def feature_means(df):
    """Mean of each feature per category and writer (human first). Typography, framing flags and
    formatting are not comparable with human text (see the module docstring)."""
    order = ["human"] + MODELS
    rows = []
    for cat in CATEGORIES:
        g = df[(df.category == cat) & df.model.isin(order)].groupby("model")[MEAN_COLS].mean().reindex(order).round(3)
        print(f"\n  {cat} (rows = feature, columns = writer)")
        print(g.T.to_string())
        rows.append(g.assign(category=cat).reset_index())
    return pd.concat(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default=str(FEATURES))
    ap.add_argument("--split", default=str(SPLIT))
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)
    pd.set_option("display.width", 200, "display.max_columns", 30)

    df = pd.read_csv(args.features)
    df = df[(df.exclude == 0) & (df.n_words > 0) & (df.model.isin(MODELS) | (df.model == "human"))].reset_index(drop=True)
    split = json.load(open(args.split, encoding="utf-8"))
    train_ids, test_ids = set(split["train"]), set(split["test"])
    print(f"{len(df)} usable texts | train prompts {len(train_ids)}, test prompts {len(test_ids)} "
          f"(split seed {split.get('seed')})")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- A
    a_rows, fp_rows, confusions = [], [], {}
    for cat in CATEGORIES + ["pooled"]:
        for name, cols in FEATURE_SETS.items():
            pipe, used, te, pred, row = source_model(df, cat, cols, train_ids, test_ids, a_rows)
            row["features"] = name
            if name in ("no_typography", "style_core") and cat != "pooled":
                fp_rows += fingerprints(pipe, used, cat, name)
            if name == "no_typography" and cat != "pooled":
                labels = sorted(MODELS)
                confusions[cat] = pd.DataFrame(confusion_matrix(te.model, pred, labels=labels), index=labels, columns=labels)
    a = pd.DataFrame(a_rows)
    print("\n== A. Which model wrote it? (5 classes, chance = 0.20)")
    print(a.pivot(index="features", columns="category", values="test_accuracy")[CATEGORIES + ["pooled"]]
          .rename_axis("held-out test accuracy").to_string())
    print(a.assign(cv=lambda x: x.cv_accuracy_mean.astype(str) + " +- " + x.cv_accuracy_sd.astype(str))
          .pivot(index="features", columns="category", values="cv")[CATEGORIES + ["pooled"]]
          .rename_axis("5-fold prompt-grouped CV accuracy").to_string())
    for cat, cm in confusions.items():
        print(f"\nconfusion matrix, {cat}, no_typography (rows = true model, columns = predicted):\n{cm.to_string()}")
    fp = pd.DataFrame(fp_rows)
    for setname, note in (("style_core", "rhythm, dashes, vocabulary only - the cleanest fingerprints"),
                          ("no_typography", "also length, formatting, framing, placeholders")):
        print(f"\n== fingerprints: top features per model (standardized coefficient), {setname} ({note})")
        for (cat, m), g in fp[fp.features == setname].groupby(["category", "model"]):
            print(f"  {cat:5} {m:9} " + ", ".join(f"{r.feature} ({r.std_coef:+.2f})" for r in g.itertuples()))
    a.to_csv(OUT_DIR / "source_model_accuracy.csv", index=False)
    fp.to_csv(OUT_DIR / "fingerprints.csv", index=False)

    # ---- B
    b_rows, shared, matched = [], [], []
    for cat in CATEGORIES:
        human_vs_ai(df, cat, train_ids, test_ids, b_rows, shared, matched)
    b = pd.DataFrame(b_rows)
    print("\n== B. Human vs AI (AUC; 0.5 = indistinguishable, 1.0 = perfectly separable)")
    print(b[b.versus == "all five models"][["category", "n_human", "n_ai", "test_auc", "test_balanced_acc",
                                            "cv_auc", "cv_auc_with_length", "cv_auc_with_emdash"]].to_string(index=False))
    print("\neach model vs human (cv_auc; lower = closer to human):")
    print(b[b.versus != "all five models"].pivot(index="versus", columns="category", values="cv_auc")[CATEGORIES].to_string())
    s = pd.DataFrame(shared)
    print("\nshared voice: biggest AI-vs-human differences (Cohen's d; + = more in AI text)")
    for cat in CATEGORIES:
        g = s[s.category == cat].reindex(s[s.category == cat].cohens_d.abs().sort_values(ascending=False).index).head(6)
        print(f"  {cat:5} " + "; ".join(f"{r.feature} d={r.cohens_d:+.2f} ({r.human_mean} -> {r.ai_mean})" for r in g.itertuples()))
    mt = pd.DataFrame(matched)
    print("\nlength-matched check (AI texts within +-30% of the human text's length):")
    print(mt.to_string(index=False) if len(mt) else "  too few length-matched texts")
    b.to_csv(OUT_DIR / "human_vs_ai.csv", index=False)
    s.to_csv(OUT_DIR / "shared_voice.csv", index=False)
    mt.to_csv(OUT_DIR / "length_matched.csv", index=False)
    print("\n== C. Feature means per writer (descriptive; after stripping subject lines, titles and closing offers)")
    feature_means(df).to_csv(OUT_DIR / "feature_means.csv", index=False)
    print(f"\nsaved CSVs to {OUT_DIR}")


if __name__ == "__main__":
    main()
